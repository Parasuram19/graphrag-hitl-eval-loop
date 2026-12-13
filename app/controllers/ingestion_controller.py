class IngestionController:
    def __init__(self, service):
        self.service = service

    def ingest_document(self, payload):
        return self.service.ingest_document(payload)

    def ingest_file(
        self,
        *,
        file_bytes: bytes,
        filename: str,
        title: str | None = None,
        document_id: str | None = None,
        allowed_roles: list[str] | None = None,
        parser_preference: str = "auto",
        auto_extract: bool = True,
    ):
        return self.service.ingest_file(
            file_bytes=file_bytes,
            filename=filename,
            title=title,
            document_id=document_id,
            allowed_roles=allowed_roles,
            parser_preference=parser_preference,
            auto_extract=auto_extract,
        )
