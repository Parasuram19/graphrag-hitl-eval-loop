import re
from collections import defaultdict
from typing import Any, Dict, List, Optional


class Neo4jRepository:
    def __init__(
        self,
        driver,
        database: str,
        vector_index_name: str,
        embedding_dimension: int,
    ):
        self.driver = driver
        self.database = database
        self.vector_index_name = self._sanitize_identifier(vector_index_name)
        self.embedding_dimension = int(embedding_dimension)

    @staticmethod
    def _sanitize_identifier(value: str) -> str:
        value = re.sub(r"[^A-Za-z0-9_]+", "_", value or "")
        return value or "chunk_embedding"

    @staticmethod
    def _sanitize_relationship_type(value: str) -> Optional[str]:
        value = re.sub(r"[^A-Za-z0-9_]+", "_", (value or "").upper())
        value = re.sub(r"_+", "_", value).strip("_")

        if not value or not re.fullmatch(r"[A-Z][A-Z0-9_]*", value):
            return None

        return value

    def ensure_schema(self) -> None:
        constraint_queries = [
            "CREATE CONSTRAINT document_id_unique IF NOT EXISTS FOR (d:Document) REQUIRE d.id IS UNIQUE",
            "CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS FOR (c:Chunk) REQUIRE c.id IS UNIQUE",
            "CREATE CONSTRAINT entity_name_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE",
            "CREATE CONSTRAINT role_name_unique IF NOT EXISTS FOR (r:Role) REQUIRE r.name IS UNIQUE",
            "CREATE CONSTRAINT user_id_unique IF NOT EXISTS FOR (u:User) REQUIRE u.id IS UNIQUE",
            "CREATE CONSTRAINT issue_id_unique IF NOT EXISTS FOR (i:Issue) REQUIRE i.id IS UNIQUE",
            "CREATE CONSTRAINT audit_id_unique IF NOT EXISTS FOR (a:AuditRun) REQUIRE a.id IS UNIQUE",
        ]

        with self.driver.session(database=self.database) as session:
            # 1. Create constraints
            for query in constraint_queries:
                session.run(query).consume()

            # 2. Check if vector index exists and has correct dimensions
            result = session.run(
                "SHOW INDEXES YIELD name, type, options WHERE name = $name AND type = 'VECTOR' RETURN options",
                name=self.vector_index_name
            ).single()

            needs_creation = True
            if result:
                options = result["options"] or {}
                index_config = options.get("indexConfig", {})
                current_dims = index_config.get("vector.dimensions")
                
                if current_dims == self.embedding_dimension:
                    print(f"✅ Vector index '{self.vector_index_name}' already exists with correct dimensions ({current_dims}).")
                    needs_creation = False
                else:
                    print(f"⚠️ Vector index '{self.vector_index_name}' exists but has {current_dims} dimensions (expected {self.embedding_dimension}). Dropping and recreating...")
                    session.run(f"DROP INDEX {self.vector_index_name}").consume()

            # 3. Create index if needed
            if needs_creation:
                vector_query = f"""
                CREATE VECTOR INDEX {self.vector_index_name} 
                FOR (c:Chunk) ON (c.embedding)
                OPTIONS {{indexConfig: {{`vector.dimensions`: {self.embedding_dimension}, `vector.similarity_function`: 'cosine'}}}}
                """
                print(f"Creating vector index '{self.vector_index_name}' with {self.embedding_dimension} dimensions...")
                session.run(vector_query).consume()

    def save_document(
        self,
        *,
        document_id: str,
        title: str,
        metadata_json: str,
        allowed_roles: List[str],
        chunks: List[Dict[str, Any]],
        entities: List[Dict[str, Any]],
        relationships: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        def _tx(tx):
            tx.run(
                """
                MATCH (d:Document {id: $document_id})
                OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c:Chunk)
                DETACH DELETE c
                """,
                document_id=document_id,
            )

            tx.run(
                """
                MATCH (d:Document {id: $document_id})
                OPTIONAL MATCH (d)-[m:MENTIONS]->()
                DELETE m
                """,
                document_id=document_id,
            )

            tx.run(
                """
                MATCH (d:Document {id: $document_id})
                OPTIONAL MATCH (:Role)-[access:CAN_ACCESS]->(d)
                DELETE access
                """,
                document_id=document_id,
            )

            tx.run(
                """
                MERGE (d:Document {id: $document_id})
                SET d.title = $title,
                    d.metadata = $metadata_json,
                    d.public = $public,
                    d.updated_at = datetime(),
                    d.created_at = coalesce(d.created_at, datetime())
                """,
                document_id=document_id,
                title=title,
                metadata_json=metadata_json,
                public=len(allowed_roles) == 0,
            )

            if allowed_roles:
                tx.run(
                    """
                    UNWIND $roles AS role_name
                    MERGE (r:Role {name: role_name})
                    WITH r
                    MATCH (d:Document {id: $document_id})
                    MERGE (r)-[:CAN_ACCESS]->(d)
                    """,
                    roles=allowed_roles,
                    document_id=document_id,
                )

            if chunks:
                tx.run(
                    """
                    UNWIND $chunks AS chunk
                    MATCH (d:Document {id: $document_id})
                    MERGE (c:Chunk {id: chunk.id})
                    SET c.content = chunk.content,
                        c.chunk_index = chunk.index,
                        c.embedding = chunk.embedding,
                        c.document_id = $document_id,
                        c.updated_at = datetime()
                    MERGE (d)-[:HAS_CHUNK]->(c)
                    """,
                    chunks=chunks,
                    document_id=document_id,
                )

            if entities:
                tx.run(
                    """
                    UNWIND $entities AS entity
                    MERGE (e:Entity {name: entity.name})
                    SET e.kind = coalesce(entity.kind, e.kind),
                        e.updated_at = datetime()
                    WITH e, entity
                    MATCH (d:Document {id: $document_id})
                    MERGE (d)-[:MENTIONS]->(e)
                    WITH e, entity
                    UNWIND entity.chunk_ids AS chunk_id
                    MATCH (c:Chunk {id: chunk_id})
                    MERGE (c)-[:MENTIONS]->(e)
                    """,
                    entities=entities,
                    document_id=document_id,
                )

            grouped_relationships = defaultdict(list)

            for relationship in relationships:
                rel_type = self._sanitize_relationship_type(
                    relationship.get("type", "")
                )
                source = relationship.get("source")
                target = relationship.get("target")

                if rel_type and source and target:
                    grouped_relationships[rel_type].append(
                        {
                            "source": source,
                            "target": target,
                        }
                    )

            for rel_type, pairs in grouped_relationships.items():
                tx.run(
                    f"""
                    UNWIND $pairs AS pair
                    MATCH (a:Entity {{name: pair.source}})
                    MATCH (b:Entity {{name: pair.target}})
                    MERGE (a)-[:{rel_type}]->(b)
                    """,
                    pairs=pairs,
                )

            result = tx.run(
                """
                MATCH (d:Document {id: $document_id})
                OPTIONAL MATCH (d)-[:HAS_CHUNK]->(c:Chunk)
                OPTIONAL MATCH (d)-[:MENTIONS]->(e:Entity)
                RETURN count(DISTINCT c) AS chunks_saved,
                       count(DISTINCT e) AS entities_saved
                """,
                document_id=document_id,
            ).single()

            return {
                "chunks_saved": result["chunks_saved"],
                "entities_saved": result["entities_saved"],
            }

                # NEW (Correct):
        with self.driver.session(database=self.database) as session:
            return session.execute_write(_tx)

    def vector_search(
        self,
        embedding: List[float],
        limit: int,
        user_roles: List[str] = None,
    ) -> List[Dict[str, Any]]:
        
        # If no roles provided, only return public documents
        if user_roles is None:
            user_roles = []

        query = f"""
        CALL db.index.vector.queryNodes('{self.vector_index_name}', $limit, $embedding)
        YIELD node AS chunk, score
        MATCH (d:Document {{id: chunk.document_id}})
        WHERE d.public = true
           OR EXISTS {{
                MATCH (r:Role)-[:CAN_ACCESS]->(d)
                WHERE r.name IN $user_roles
           }}
        RETURN chunk.id AS chunk_id,
               chunk.content AS content,
               d.title AS document_title,
               score AS score
        ORDER BY score DESC
        """

        with self.driver.session(database=self.database) as session:
            result = session.run(
                query,
                limit=limit,
                embedding=embedding,
                user_roles=user_roles,
            )
            return [record.data() for record in result]

    def graph_search(
        self,
        terms: List[str],
        limit: int,
        user_roles: List[str] = None,
    ) -> List[Dict[str, Any]]:
        if not terms:
            return []

        if user_roles is None:
            user_roles = []

        query = """
        UNWIND $terms AS term
        MATCH (e:Entity)
        WHERE toLower(e.name) CONTAINS toLower(term)
        MATCH (e)<-[:MENTIONS]-(c:Chunk)
        MATCH (d:Document {id: c.document_id})
        WHERE d.public = true
           OR EXISTS {
                MATCH (r:Role)-[:CAN_ACCESS]->(d)
                WHERE r.name IN $user_roles
           }
        WITH c, d, e, count(DISTINCT term) AS term_matches
        WITH c,
             d,
             collect(DISTINCT e.name) AS matched_entities,
             sum(term_matches) AS score
        RETURN c.id AS chunk_id,
               c.content AS content,
               d.title AS document_title,
               score AS score,
               matched_entities AS matched_entities
        ORDER BY score DESC
        LIMIT $limit
        """

        with self.driver.session(database=self.database) as session:
            result = session.run(
                query,
                terms=terms,
                limit=limit,
                user_roles=user_roles,
            )
            return [record.data() for record in result]

    def store_feedback(
        self,
        *,
        query: str,
        generated_answer: str,
        feedback_type: str,
        rating: int,
        comment: str,
        correction: str,
        chunk_ids: List[str],
        entity_names: List[str],
        document_titles: List[str],
        user_id: str,
    ) -> Dict[str, Any]:
        
        def _tx(tx):
            # 1. Create Feedback node
            result = tx.run(
                """
                CREATE (f:Feedback {
                    id: randomUUID(),
                    query: $query,
                    generated_answer: $generated_answer,
                    feedback_type: $feedback_type,
                    rating: $rating,
                    comment: $comment,
                    correction: $correction,
                    created_at: datetime()
                })
                RETURN f.id AS feedback_id
                """,
                query=query,
                generated_answer=generated_answer,
                feedback_type=feedback_type,
                rating=rating,
                comment=comment or "",
                correction=correction or "",
            ).single()

            feedback_id = result["feedback_id"]

            # 2. Link to User
            if user_id:
                tx.run(
                    """
                    MERGE (u:User {id: $user_id})
                    WITH u
                    MATCH (f:Feedback {id: $feedback_id})
                    MERGE (u)-[:GAVE_FEEDBACK]->(f)
                    """,
                    user_id=user_id,
                    feedback_id=feedback_id,
                )

            # 3. Link to Chunks
            if chunk_ids:
                tx.run(
                    """
                    UNWIND $chunk_ids AS cid
                    MATCH (c:Chunk {id: cid})
                    WITH c
                    MATCH (f:Feedback {id: $feedback_id})
                    MERGE (f)-[:ABOUT_CHUNK]->(c)
                    """,
                    chunk_ids=chunk_ids,
                    feedback_id=feedback_id,
                )

            # 4. Link to Entities
            if entity_names:
                tx.run(
                    """
                    UNWIND $entity_names AS ename
                    MATCH (e:Entity {name: ename})
                    WITH e
                    MATCH (f:Feedback {id: $feedback_id})
                    MERGE (f)-[:ABOUT_ENTITY]->(e)
                    """,
                    entity_names=entity_names,
                    feedback_id=feedback_id,
                )

            # 5. Link to Documents
            if document_titles:
                tx.run(
                    """
                    UNWIND $document_titles AS dtitle
                    MATCH (d:Document {title: dtitle})
                    WITH d
                    MATCH (f:Feedback {id: $feedback_id})
                    MERGE (f)-[:ABOUT_DOCUMENT]->(d)
                    """,
                    document_titles=document_titles,
                    feedback_id=feedback_id,
                )

            return {
                "feedback_id": feedback_id,
                "linked_chunks": len(chunk_ids),
                "linked_entities": len(entity_names),
                "linked_documents": len(document_titles),
            }

        return self.driver.execute_write(_tx)

    def get_feedback_for_entity(self, entity_name: str) -> List[Dict[str, Any]]:
        """Get all feedback linked to a specific entity."""
        query = """
        MATCH (f:Feedback)-[:ABOUT_ENTITY]->(e:Entity {name: $entity_name})
        RETURN f.id, f.feedback_type, f.rating, f.comment, f.created_at
        ORDER BY f.created_at DESC
        """
        with self.driver.session(database=self.database) as session:
            result = session.run(query, entity_name=entity_name)
            return [record.data() for record in result]

    def get_negative_feedback_summary(self) -> List[Dict[str, Any]]:
        """Get summary of negative feedback grouped by entity."""
        query = """
        MATCH (f:Feedback)-[:ABOUT_ENTITY]->(e:Entity)
        WHERE f.rating = -1
        RETURN e.name AS entity_name,
               count(f) AS negative_count,
               collect(f.feedback_type) AS feedback_types
        ORDER BY negative_count DESC
        """
        with self.driver.session(database=self.database) as session:
            result = session.run(query)
            return [record.data() for record in result]

    def save_interaction(
        self,
        *,
        interaction_id: str,
        query: str,
        answer: str,
        user_id: str,
        chunk_ids: List[str],
        entity_names: List[str],
        document_titles: List[str],
    ) -> None:
        """Saves the agent's interaction context to the graph."""
        def _tx(tx):
            tx.run(
                """
                CREATE (i:Interaction {
                    id: $interaction_id,
                    query: $user_query,
                    answer: $answer,
                    created_at: datetime()
                })
                """,
                interaction_id=interaction_id, 
                user_query=query,  # FIX: Renamed from query=query to user_query=query
                answer=answer,
            )

            if user_id:
                tx.run(
                    """
                    MERGE (u:User {id: $user_id})
                    WITH u
                    MATCH (i:Interaction {id: $interaction_id})
                    MERGE (u)-[:MADE_INTERACTION]->(i)
                    """,
                    user_id=user_id, interaction_id=interaction_id,
                )

            if chunk_ids:
                tx.run(
                    """
                    UNWIND $chunk_ids AS cid
                    MATCH (c:Chunk {id: cid})
                    WITH c
                    MATCH (i:Interaction {id: $interaction_id})
                    MERGE (i)-[:RETRIEVED]->(c)
                    """,
                    chunk_ids=chunk_ids, interaction_id=interaction_id,
                )

            if entity_names:
                tx.run(
                    """
                    UNWIND $entity_names AS ename
                    MATCH (e:Entity {name: ename})
                    WITH e
                    MATCH (i:Interaction {id: $interaction_id})
                    MERGE (i)-[:IDENTIFIED]->(e)
                    """,
                    entity_names=entity_names, interaction_id=interaction_id,
                )

            if document_titles:
                tx.run(
                    """
                    UNWIND $dtitles AS dtitle
                    MATCH (d:Document {title: dtitle})
                    WITH d
                    MATCH (i:Interaction {id: $interaction_id})
                    MERGE (i)-[:CITED]->(d)
                    """,
                    dtitles=document_titles, interaction_id=interaction_id,
                )

        with self.driver.session(database=self.database) as session:
            session.execute_write(_tx)

    def store_feedback_by_interaction(
        self,
        *,
        interaction_id: str,
        feedback_type: str,
        rating: int,
        comment: str,
        user_id: str,
    ) -> Dict[str, Any]:
        """Creates feedback and auto-links it to the interaction's context."""
        def _tx(tx):
            result = tx.run(
                """
                MATCH (i:Interaction {id: $interaction_id})
                CREATE (f:Feedback {
                    id: randomUUID(),
                    feedback_type: $feedback_type,
                    rating: $rating,
                    comment: $comment,
                    created_at: datetime()
                })
                CREATE (f)-[:EVALUATES]->(i)
                
                WITH i, f
                OPTIONAL MATCH (i)-[:RETRIEVED]->(c:Chunk)
                FOREACH (x IN CASE WHEN c IS NOT NULL THEN [1] ELSE [] END | CREATE (f)-[:ABOUT_CHUNK]->(c))
                
                WITH i, f
                OPTIONAL MATCH (i)-[:IDENTIFIED]->(e:Entity)
                FOREACH (x IN CASE WHEN e IS NOT NULL THEN [1] ELSE [] END | CREATE (f)-[:ABOUT_ENTITY]->(e))
                
                WITH i, f
                OPTIONAL MATCH (i)-[:CITED]->(d:Document)
                FOREACH (x IN CASE WHEN d IS NOT NULL THEN [1] ELSE [] END | CREATE (f)-[:ABOUT_DOCUMENT]->(d))
                
                RETURN f.id AS feedback_id
                """,
                interaction_id=interaction_id,
                feedback_type=feedback_type,
                rating=rating,
                comment=comment or "",
            ).single()

            # FIX: Check if result is None (meaning the Interaction wasn't found)
            if result is None:
                raise ValueError(f"Interaction ID '{interaction_id}' not found in database. The agent may not have saved it successfully.")

            feedback_id = result["feedback_id"]

            if user_id:
                tx.run(
                    """
                    MERGE (u:User {id: $user_id})
                    WITH u
                    MATCH (f:Feedback {id: $feedback_id})
                    MERGE (u)-[:GAVE_FEEDBACK]->(f)
                    """,
                    user_id=user_id,
                    feedback_id=feedback_id,
                )

            return {"feedback_id": feedback_id, "status": "stored"}

        with self.driver.session(database=self.database) as session:
            return session.execute_write(_tx)

    # ------------------------------------------------------------------
    # Phase 2: Auditor & Negative Feedback Clustering
    # ------------------------------------------------------------------

    def get_negative_feedback_clusters(self, min_count: int = 2) -> List[Dict[str, Any]]:
        """Cluster negative feedback (rating = -1) by entity with sample comments and documents."""
        query = """
        MATCH (f:Feedback)-[:ABOUT_ENTITY]->(e:Entity)
        WHERE f.rating = -1
        OPTIONAL MATCH (f)-[:ABOUT_DOCUMENT]->(d:Document)
        WITH e,
             count(DISTINCT f) AS negative_count,
             collect(DISTINCT f.feedback_type) AS feedback_types,
             collect(DISTINCT f.comment) AS comments,
             collect(DISTINCT d.title) AS affected_documents
        WHERE negative_count >= $min_count
        RETURN e.name AS entity_name,
               negative_count,
               feedback_types,
               [c IN comments WHERE c IS NOT NULL AND c <> ''][0..5] AS sample_comments,
               [doc IN affected_documents WHERE doc IS NOT NULL] AS affected_documents
        ORDER BY negative_count DESC
        """
        with self.driver.session(database=self.database) as session:
            result = session.run(query, min_count=min_count)
            return [record.data() for record in result]

    def save_audit_run(
        self,
        *,
        audit_id: str,
        avg_faithfulness: float,
        avg_context_precision: float,
        avg_answer_relevance: float,
        pass_rate: float,
        total_cases: int,
        status: str,
    ) -> None:
        """Persist an evaluation audit run summary in Neo4j."""
        query = """
        CREATE (a:AuditRun {
            id: $audit_id,
            avg_faithfulness: $avg_faithfulness,
            avg_context_precision: $avg_context_precision,
            avg_answer_relevance: $avg_answer_relevance,
            pass_rate: $pass_rate,
            total_cases: $total_cases,
            status: $status,
            created_at: datetime()
        })
        """
        with self.driver.session(database=self.database) as session:
            session.run(
                query,
                audit_id=audit_id,
                avg_faithfulness=avg_faithfulness,
                avg_context_precision=avg_context_precision,
                avg_answer_relevance=avg_answer_relevance,
                pass_rate=pass_rate,
                total_cases=total_cases,
                status=status,
            ).consume()

    # ------------------------------------------------------------------
    # Phase 3: Self-Healing Issues & Safe Cypher Remediation
    # ------------------------------------------------------------------

    def get_graph_context_for_entity(self, entity_name: str) -> Dict[str, Any]:
        """Fetch existing relationships and mentioning documents for an entity."""
        query = """
        OPTIONAL MATCH (e:Entity {name: $entity_name})
        OPTIONAL MATCH (e)-[r]->(out_e:Entity)
        OPTIONAL MATCH (in_e:Entity)-[r_in]->(e)
        OPTIONAL MATCH (d:Document)-[:MENTIONS]->(e)
        RETURN e.name AS entity_name,
               e.kind AS entity_kind,
               collect(DISTINCT {type: type(r), target: out_e.name}) AS outgoing_relationships,
               collect(DISTINCT {source: in_e.name, type: type(r_in)}) AS incoming_relationships,
               collect(DISTINCT d.title) AS documents
        """
        with self.driver.session(database=self.database) as session:
            record = session.run(query, entity_name=entity_name).single()
            return record.data() if record else {"entity_name": entity_name}

    def create_issue(
        self,
        *,
        issue_id: str,
        title: str,
        description: str,
        source_type: str,
        severity: str,
        target_entity: Optional[str],
        proposed_cypher: Optional[str],
        rationale: Optional[str],
        audit_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Create an (:Issue) node linked to target entity and optional audit run."""
        def _tx(tx):
            rec = tx.run(
                """
                CREATE (issue:Issue {
                    id: $issue_id,
                    title: $title,
                    description: $description,
                    source_type: $source_type,
                    severity: $severity,
                    status: 'PENDING_APPROVAL',
                    target_entity: $target_entity,
                    proposed_cypher: $proposed_cypher,
                    rationale: $rationale,
                    created_at: toString(datetime()),
                    updated_at: toString(datetime())
                })
                RETURN issue {.*} AS issue
                """,
                issue_id=issue_id,
                title=title,
                description=description,
                source_type=source_type,
                severity=severity,
                target_entity=target_entity,
                proposed_cypher=proposed_cypher,
                rationale=rationale,
            ).single()

            if target_entity:
                tx.run(
                    """
                    MATCH (issue:Issue {id: $issue_id})
                    MATCH (e:Entity {name: $target_entity})
                    MERGE (issue)-[:TARGETS]->(e)
                    """,
                    issue_id=issue_id,
                    target_entity=target_entity,
                )

            if audit_id:
                tx.run(
                    """
                    MATCH (issue:Issue {id: $issue_id})
                    MATCH (a:AuditRun {id: $audit_id})
                    MERGE (issue)-[:DETECTED_BY]->(a)
                    """,
                    issue_id=issue_id,
                    audit_id=audit_id,
                )

            return rec["issue"]

        with self.driver.session(database=self.database) as session:
            return session.execute_write(_tx)

    def list_issues(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        query = """
        MATCH (issue:Issue)
        WHERE $status IS NULL OR issue.status = $status
        RETURN issue {.*} AS issue
        ORDER BY issue.created_at DESC
        """
        with self.driver.session(database=self.database) as session:
            result = session.run(query, status=status)
            return [record["issue"] for record in result]

    def get_issue(self, issue_id: str) -> Optional[Dict[str, Any]]:
        query = """
        MATCH (issue:Issue {id: $issue_id})
        RETURN issue {.*} AS issue
        """
        with self.driver.session(database=self.database) as session:
            rec = session.run(query, issue_id=issue_id).single()
            return rec["issue"] if rec else None

    def update_issue_status(
        self,
        *,
        issue_id: str,
        status: str,
        reviewer_id: Optional[str] = None,
        review_note: Optional[str] = None,
        proposed_cypher: Optional[str] = None,
        execution_result: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        query = """
        MATCH (issue:Issue {id: $issue_id})
        SET issue.status = $status,
            issue.reviewer_id = coalesce($reviewer_id, issue.reviewer_id),
            issue.review_note = coalesce($review_note, issue.review_note),
            issue.proposed_cypher = coalesce($proposed_cypher, issue.proposed_cypher),
            issue.execution_result = coalesce($execution_result, issue.execution_result),
            issue.updated_at = toString(datetime())
        RETURN issue {.*} AS issue
        """
        with self.driver.session(database=self.database) as session:
            rec = session.run(
                query,
                issue_id=issue_id,
                status=status,
                reviewer_id=reviewer_id,
                review_note=review_note,
                proposed_cypher=proposed_cypher,
                execution_result=execution_result,
            ).single()
            return rec["issue"] if rec else None

    @staticmethod
    def validate_safe_cypher(cypher: str) -> None:
        """Reject destructive or administrative Cypher statements before execution."""
        if not cypher or not cypher.strip():
            raise ValueError("Cypher patch cannot be empty.")

        forbidden_patterns = [
            r"\bDROP\b",
            r"\bDETACH\s+DELETE\b",
            r"\bDELETE\b",
            r"\bREMOVE\b",
            r"\bLOAD\s+CSV\b",
            r"\bCALL\s+dbms\b",
            r"\bCALL\s+apoc\b",
            r"\bCREATE\s+INDEX\b",
            r"\bCREATE\s+CONSTRAINT\b",
        ]
        for pattern in forbidden_patterns:
            if re.search(pattern, cypher, flags=re.IGNORECASE):
                raise ValueError(
                    f"Unsafe Cypher operation blocked by guardrail: matched '{pattern}'."
                )

    def execute_approved_cypher(self, cypher: str) -> Dict[str, Any]:
        """Validate and execute an admin-approved Cypher patch."""
        self.validate_safe_cypher(cypher)

        def _tx(tx):
            result = tx.run(cypher)
            summary = result.consume()
            counters = summary.counters
            return {
                "nodes_created": counters.nodes_created,
                "relationships_created": counters.relationships_created,
                "properties_set": counters.properties_set,
                "labels_added": counters.labels_added,
            }

        with self.driver.session(database=self.database) as session:
            return session.execute_write(_tx)

    # ------------------------------------------------------------------
    # Phase 4: User Personalization (UserMemory)
    # ------------------------------------------------------------------

    def upsert_user_memory(
        self,
        *,
        user_id: str,
        response_style: str,
        tone: str,
        preferred_format: str,
        custom_instructions: Optional[str] = None,
    ) -> Dict[str, Any]:
        query = """
        MERGE (u:User {id: $user_id})
        MERGE (u)-[:HAS_MEMORY]->(m:UserMemory {user_id: $user_id})
        SET m.response_style = $response_style,
            m.tone = $tone,
            m.preferred_format = $preferred_format,
            m.custom_instructions = $custom_instructions,
            m.updated_at = toString(datetime())
        RETURN m {.*} AS memory
        """
        with self.driver.session(database=self.database) as session:
            rec = session.run(
                query,
                user_id=user_id,
                response_style=response_style,
                tone=tone,
                preferred_format=preferred_format,
                custom_instructions=custom_instructions,
            ).single()
            return rec["memory"]

    def get_user_memory(self, user_id: str) -> Optional[Dict[str, Any]]:
        if not user_id:
            return None
        query = """
        MATCH (u:User {id: $user_id})-[:HAS_MEMORY]->(m:UserMemory)
        RETURN m {.*} AS memory
        """
        with self.driver.session(database=self.database) as session:
            rec = session.run(query, user_id=user_id).single()
            return rec["memory"] if rec else None