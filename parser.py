import os
import nest_asyncio
from config import get_config

# Apply nest_asyncio to prevent event loop issues
nest_asyncio.apply()

class DocumentParser:
    def __init__(self):
        self.config = get_config()
        self.cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "parsed_cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        
    def get_cache_path(self, file_path: str) -> str:
        base_name = os.path.basename(file_path)
        return os.path.join(self.cache_dir, f"{base_name}.md")
        
    def parse_pdf(self, file_path: str, force_reparse: bool = False, status_callback=None) -> str:
        """
        Parses a PDF using LlamaParse, with local caching.
        Falls back to local PyPDF extraction if LLAMA_CLOUD_API_KEY is missing or parser fails.
        """
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")
            
        cache_path = self.get_cache_path(file_path)
        if os.path.exists(cache_path) and not force_reparse:
            if status_callback:
                status_callback("Loading parsed content from local cache...")
            with open(cache_path, "r", encoding="utf-8") as f:
                return f.read()
                
        # Check API key
        self.config = get_config() # Reload config
        api_key = self.config.get("LLAMA_CLOUD_API_KEY")
        if not api_key:
            if status_callback:
                status_callback("Warning: LLAMA_CLOUD_API_KEY is not set. Falling back to basic local parser...")
            return self._fallback_parse(file_path)
            
        try:
            if status_callback:
                status_callback("Contacting LlamaParse Cloud Service... (parsing tables and charts)")
            
            from llama_parse import LlamaParse
            
            # Initialize LlamaParse
            parser = LlamaParse(
                api_key=api_key,
                result_type="markdown",  # markdown preserves tables and text layout
                verbose=False
            )
            
            # Parse document
            documents = parser.load_data(file_path)
            
            # Combine pages into a single markdown block
            markdown_content = "\n\n".join([doc.text for doc in documents])
            
            # Save to cache
            with open(cache_path, "w", encoding="utf-8") as f:
                f.write(markdown_content)
                
            if status_callback:
                status_callback(f"Successfully parsed and cached document.")
            return markdown_content
            
        except Exception as e:
            if status_callback:
                status_callback(f"LlamaParse error: {e}. Falling back to basic local parser...")
            return self._fallback_parse(file_path)
            
    def _fallback_parse(self, file_path: str) -> str:
        """Extracts text using standard pypdf. Tables and layout will be lost."""
        try:
            import pypdf
            reader = pypdf.PdfReader(file_path)
            text_parts = []
            for i, page in enumerate(reader.pages):
                text = page.extract_text()
                if text:
                    text_parts.append(f"## Page {i+1}\n\n{text}")
            return "\n\n".join(text_parts)
        except Exception as e:
            raise RuntimeError(f"Fallback parsing failed: {e}")
