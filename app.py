import os
import sys
from typing import List

# Import Rich elements
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.markdown import Markdown
from rich.prompt import Prompt, Confirm
from rich.text import Text
from rich.align import Align
from rich.live import Live

# Import local modules
import config
from parser import DocumentParser
from rag_engine import RAGEngine

# Initialize Rich Console
console = Console()

# LangChain message structures
from langchain_core.messages import HumanMessage, AIMessage

class ChatbotTerminal:
    def __init__(self):
        self.parser = DocumentParser()
        self.rag = None
        self.chat_history = []
        
    def show_banner(self):
        """Displays a beautiful cyberpunk-style ASCII art banner."""
        banner_text = """
██████╗  █████╗  ██████╗      ██████╗██╗  ██╗ █████╗ ████████╗██████╗  ██████╗ ████████╗
██╔══██╗██╔══██╗██╔════╝     ██╔════╝██║  ██║██╔══██╗╚══██╔══╝██╔══██╗██╔═══██╗╚══██╔══╝
██████╔╝███████║██║  ███╗    ██║     ███████║███████║   ██║   ██████╔╝██║   ██║   ██║   
██╔══██╗██╔══██║██║   ██║    ██║     ██╔══██║██╔══██║   ██║   ██╔══██╗██║   ██║   ██║   
██║  ██║██║  ██║╚██████╔╝    ╚██████╗██║  ██║██║  ██║   ██║   ██████╔╝╚██████╔╝   ██║   
╚═╝  ╚═╝╚═╝  ╚═╝ ╚═════╝      ╚═════╝╚═╝  ╚═╝╚═╝  ╚═╝   ╚═╝   ╚═════╝  ╚═════╝    ╚═╝   
        """
        styled_banner = Text(banner_text, style="bold cyan")
        subtitle = Text("LlamaParse + LangChain Multi-Model RAG Engine", style="italic white")
        
        console.print(Panel(
            Align.center(Text.assemble(styled_banner, "\n", subtitle)),
            border_style="cyan",
            title="[bold red]SYSTEM TERMINAL v1.0.0[/]",
            subtitle="[green]Ready[/]"
        ))

    def setup_env_keys_interactively(self, provider: str):
        """Checks keys for a provider and interactive prompts if missing."""
        cfg = config.get_config()
        
        # 1. Check LlamaParse Key
        if not cfg["LLAMA_CLOUD_API_KEY"]:
            console.print(Panel(
                "[yellow]LlamaCloud API Key is missing![/]\n"
                "LlamaParse is required to extract high-fidelity tables, charts, and layouts from PDFs.\n"
                "Get a free key here: [cyan underline]https://cloud.llamaindex.ai/[/]",
                title="LlamaParse Configuration Required",
                border_style="yellow"
            ))
            key = Prompt.ask("Enter LLAMA_CLOUD_API_KEY (or press Enter to skip and use basic fallback)")
            if key.strip():
                config.update_config_key("LLAMA_CLOUD_API_KEY", key.strip())
                
        # 2. Check Provider Key
        if provider == "gemini" and not cfg["GOOGLE_API_KEY"]:
            console.print(Panel(
                "[yellow]Google Gemini API Key is missing![/]\n"
                "Get a key here: [cyan underline]https://aistudio.google.com/[/]",
                title="Gemini Configuration Required",
                border_style="yellow"
            ))
            key = Prompt.ask("Enter GOOGLE_API_KEY")
            if key.strip():
                config.update_config_key("GOOGLE_API_KEY", key.strip())
                
        elif provider == "openai" and not cfg["OPENAI_API_KEY"]:
            console.print(Panel(
                "[yellow]OpenAI API Key is missing![/]\n"
                "Get a key here: [cyan underline]https://platform.openai.com/[/]",
                title="OpenAI Configuration Required",
                border_style="yellow"
            ))
            key = Prompt.ask("Enter OPENAI_API_KEY")
            if key.strip():
                config.update_config_key("OPENAI_API_KEY", key.strip())

    def start_rag_engine(self):
        """Starts or reloads the RAG engine."""
        cfg = config.get_config()
        provider = cfg["LLM_PROVIDER"]
        
        # Validate settings
        is_valid, missing = config.validate_config(provider)
        if not is_valid:
            # Try to resolve interactively
            self.setup_env_keys_interactively(provider)
            # Recheck
            is_valid, missing = config.validate_config(provider)
            if not is_valid and provider != "ollama":
                console.print(f"[bold red]Initialization Error: Missing critical config keys: {', '.join(missing)}[/]")
                console.print("[yellow]Please set them in the .env file or run the application again.[/]")
                sys.exit(1)
                
        # Load engine
        with console.status(f"[bold green]Starting RAG engine using provider: [yellow]{provider.upper()}[/]...[/]"):
            try:
                if self.rag is None:
                    self.rag = RAGEngine()
                else:
                    self.rag.reload_engine()
                console.print(f"[bold green]✓ RAG Backend Initialized with provider: [yellow]{provider.upper()}[/][/]")
            except Exception as e:
                console.print(f"[bold red]Failed to start RAG Engine: {e}[/]")
                sys.exit(1)

    def print_help(self):
        """Prints a beautiful table of commands."""
        table = Table(title="Available Terminal Commands", show_header=True, header_style="bold magenta", border_style="dim")
        table.add_column("Command", style="cyan")
        table.add_column("Description", style="white")
        
        table.add_row("/load <filepath>", "Parse and ingest a PDF file into the vector database (using LlamaParse)")
        table.add_row("/list", "List all ingested documents")
        table.add_row("/provider <name>", "Switch LLM provider (gemini, openai, ollama)")
        table.add_row("/clear", "Clear chat history")
        table.add_row("/dbreset", "Completely clear and reset the vector database")
        table.add_row("/info", "Show current system configuration status")
        table.add_row("/help", "Show this help table")
        table.add_row("/exit", "Exit the terminal chatbot")
        
        console.print(table)

    def print_info(self):
        """Prints the system config state."""
        cfg = config.get_config()
        table = Table(title="System Status", show_header=True, header_style="bold green")
        table.add_column("Property", style="bold cyan")
        table.add_column("Value", style="yellow")
        
        table.add_row("LLM Provider", cfg["LLM_PROVIDER"].upper())
        table.add_row("LlamaParse API Key", "✓ Set" if cfg["LLAMA_CLOUD_API_KEY"] else "✕ Not Set (Falling back to PyPDF)")
        table.add_row("Google API Key", "✓ Set" if cfg["GOOGLE_API_KEY"] else "✕ Not Set")
        table.add_row("OpenAI API Key", "✓ Set" if cfg["OPENAI_API_KEY"] else "✕ Not Set")
        table.add_row("Ollama Base URL", cfg["OLLAMA_BASE_URL"])
        table.add_row("Database Location", cfg["DB_DIR"])
        
        # Indexed documents
        indexed_docs = self.rag.get_indexed_documents()
        table.add_row("Indexed Files Count", str(len(indexed_docs)))
        
        console.print(Panel(table, border_style="green", title="System Details"))

    def handle_load_command(self, filepath: str):
        """Handles parsing and ingesting a document."""
        if not filepath:
            console.print("[red]Error: Please specify the path to a PDF file. Usage: /load <path>[/]")
            return
            
        filepath = filepath.strip().strip('"').strip("'")
        if not os.path.exists(filepath):
            console.print(f"[red]Error: File not found at '{filepath}'[/]")
            return
            
        if not filepath.lower().endswith(".pdf"):
            console.print("[yellow]Warning: LlamaParse and RAG are optimized for PDFs. Proceeding, but results may vary.[/]")

        # 1. Parse using DocumentParser (uses LlamaParse)
        markdown_content = ""
        def update_status(msg):
            console.print(f"[blue]» {msg}[/]")
            
        with console.status(f"[bold green]Ingesting '{os.path.basename(filepath)}'...[/]") as status:
            try:
                markdown_content = self.parser.parse_pdf(filepath, status_callback=status.update)
            except Exception as e:
                console.print(f"[red]Error parsing document: {e}[/]")
                return
                
            # 2. Ingest to Vector DB
            console.print("[bold green]Splitting text and indexing into Chroma...[/]")
            try:
                def ingest_status(msg):
                    console.print(f"[blue]» {msg}[/]")
                self.rag.ingest_document(filepath, markdown_content, status_callback=ingest_status)
                console.print(f"[bold green]✓ Ingestion Complete! File: [yellow]{os.path.basename(filepath)}[/][/]")
            except Exception as e:
                console.print(f"[red]Error indexing document: {e}[/]")

    def handle_provider_command(self, provider: str):
        """Handles switching the LLM provider."""
        if not provider:
            console.print("[red]Error: Please specify a provider. Usage: /provider <gemini|openai|ollama>[/]")
            return
            
        provider = provider.strip().lower()
        if provider not in ["gemini", "openai", "ollama"]:
            console.print(f"[red]Error: Provider must be 'gemini', 'openai', or 'ollama'.[/]")
            return
            
        config.update_config_key("LLM_PROVIDER", provider)
        console.print(f"[bold green]Provider switched to [yellow]{provider.upper()}[/]. Restarting RAG Engine...[/]")
        self.start_rag_engine()

    def run(self):
        """Main loop of the chatbot terminal."""
        self.show_banner()
        self.start_rag_engine()
        console.print("\n[bold green]System Initialized. Type [yellow]/help[/] to view command options.[/]")
        console.print("[bold green]Use [yellow]/load <path>[/] to parse and index your PDF, then ask questions![/]\n")
        
        while True:
            try:
                # Get user input
                user_input = Prompt.ask("\n[bold magenta]user@rag-terminal[/]")
                user_input = user_input.strip()
                
                if not user_input:
                    continue
                
                # Check for commands
                if user_input.startswith("/"):
                    parts = user_input.split(" ", 1)
                    cmd = parts[0].lower()
                    args = parts[1] if len(parts) > 1 else ""
                    
                    if cmd in ["/exit", "/quit"]:
                        console.print("[bold red]Shutting down terminal. Goodbye![/]")
                        break
                    elif cmd == "/help":
                        self.print_help()
                    elif cmd == "/info":
                        self.print_info()
                    elif cmd == "/load":
                        self.handle_load_command(args)
                    elif cmd == "/provider":
                        self.handle_provider_command(args)
                    elif cmd == "/clear":
                        self.chat_history = []
                        console.print("[green]Chat history cleared.[/]")
                    elif cmd == "/list":
                        docs = self.rag.get_indexed_documents()
                        if docs:
                            console.print(Panel(
                                "\n".join([f"• {os.path.basename(d)} ({d})" for d in docs]),
                                title="Ingested Documents",
                                border_style="cyan"
                            ))
                        else:
                            console.print("[yellow]No documents ingested yet. Use [bold]/load <filepath>[/] to add some.[/]")
                    elif cmd == "/dbreset":
                        if Confirm.ask("[red bold]Are you sure you want to delete the vector database?[/]"):
                            with console.status("[bold red]Resetting database...[/]"):
                                self.rag.clear_database()
                            console.print("[bold green]✓ Database reset successfully![/]")
                    else:
                        console.print(f"[red]Unknown command: {cmd}. Type /help for assistance.[/]")
                    continue
                
                # Verify we have at least one document indexed, otherwise warn
                indexed_docs = self.rag.get_indexed_documents()
                if not indexed_docs:
                    console.print("[yellow]Notice: You have not ingested any documents yet. The answer will be generated without document context. Use [/load <filepath>] to index documents.[/]")

                # Execute query
                with console.status("[bold green]Thinking...[/]"):
                    try:
                        result = self.rag.query(user_input, self.chat_history)
                    except Exception as e:
                        console.print(f"[red]Error during execution: {e}[/]")
                        continue
                
                # Extract parts
                answer = result.get("answer", "")
                context = result.get("context", [])
                
                # Print Answer
                console.print(Panel(
                    Markdown(answer),
                    title=f"[bold green]assistant ({self.rag.current_provider.upper()})[/]",
                    border_style="green"
                ))
                
                # Print Sources (Collapsible/Brief reference)
                if context:
                    sources_text = []
                    for i, doc in enumerate(context[:3]): # Show top 3 references
                        src = os.path.basename(doc.metadata.get("source", "Unknown"))
                        headers = [val for key, val in doc.metadata.items() if key.startswith("Header")]
                        section = f" > {headers[-1]}" if headers else ""
                        sources_text.append(f"[{i+1}] {src}{section} - Match: {doc.page_content[:90].strip().replace('\n', ' ')}...")
                    
                    if sources_text:
                        console.print(Text("Sources referenced:", style="bold dim"))
                        for s in sources_text:
                            console.print(Text(f"  {s}", style="dim"))
                
                # Update history
                self.chat_history.append(HumanMessage(content=user_input))
                self.chat_history.append(AIMessage(content=answer))
                
                # Keep history to a reasonable limit (last 10 messages)
                if len(self.chat_history) > 10:
                    self.chat_history = self.chat_history[-10:]
                    
            except KeyboardInterrupt:
                console.print("\n[yellow]KeyboardInterrupt. Type /exit to close terminal.[/]")
            except Exception as e:
                console.print(f"[red]Unexpected system error: {e}[/]")

if __name__ == "__main__":
    app = ChatbotTerminal()
    app.run()
