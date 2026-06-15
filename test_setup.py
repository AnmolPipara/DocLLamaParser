import sys
import importlib

packages = [
    ("dotenv", "python-dotenv"),
    ("llama_parse", "llama-parse"),
    ("langchain", "langchain"),
    ("langchain_community", "langchain-community"),
    ("langchain_google_genai", "langchain-google-genai"),
    ("chromadb", "chromadb"),
    ("rich", "rich"),
    ("pypdf", "pypdf"),
    ("nest_asyncio", "nest-asyncio")
]

print("Checking installed dependencies...")
missing_packages = []
for module_name, package_name in packages:
    try:
        importlib.import_module(module_name)
        print(f"  [OK] {package_name} is installed.")
    except ImportError:
        print(f"  [FAIL] {package_name} IS MISSING.")
        missing_packages.append(package_name)

if missing_packages:
    print("\nSome dependencies are missing. Please install them using:")
    print(f"pip install -r requirements.txt")
    sys.exit(1)
else:
    print("\nAll dependencies are successfully installed! You can run the application using:")
    print("python app.py")
    sys.exit(0)
