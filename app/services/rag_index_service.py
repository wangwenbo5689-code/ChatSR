import os


class RagIndexService:
    def __init__(self, rag):
        self.rag = rag

    @staticmethod
    def _normalized_directory(path: str) -> str:
        return os.path.normcase(os.path.abspath(str(path or "")))

    def sync_runtime_indexes(self, *, refresh_sparse: bool = True):
        if refresh_sparse:
            self.rag.hierarchical_retriever.refresh_indexes()
        self.rag.chunk_metadata = self.rag.hierarchical_retriever.build_element_metadata_index()

    def is_doc_indexed(self, doc_hash: str) -> bool:
        return any(
            isinstance(meta, dict) and meta.get("doc_hash") == doc_hash
            for meta in self.rag.chunk_metadata.values()
        )

    def merge_corpus_files(self, files: str | list[str] | None) -> list[str]:
        incoming = self._normalize_files(files)
        existing = self._normalize_files(getattr(self.rag, "corpus_files", None))
        merged = list(dict.fromkeys(existing + incoming))
        self.rag.corpus_files = merged
        return merged

    def switch_persist_directory(self, persist_directory: str):
        if not persist_directory:
            return
        same_directory = self._normalized_directory(
            persist_directory
        ) == self._normalized_directory(self.rag.chroma_persist_directory)
        self.rag.chroma_persist_directory = persist_directory
        if same_directory:
            # 检索器已绑定该目录，save/load 后只需重读 element 元数据，
            # 不再重复 refresh 两套 collection 和 BM25。
            self.rag.chunk_metadata = (
                self.rag.hierarchical_retriever.build_element_metadata_index()
            )
            return
        self.rag.hierarchical_retriever.switch_persist_directory(persist_directory)
        self.sync_runtime_indexes()

    @staticmethod
    def _normalize_files(files: str | list[str] | None) -> list[str]:
        if not files:
            return []
        if isinstance(files, str):
            files = [files]
        return [f for f in files if isinstance(f, str) and f]
