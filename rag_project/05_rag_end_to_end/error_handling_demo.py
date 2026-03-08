from __future__ import annotations

def rag_pipeline() -> str:
    raise TimeoutError("Vector DB timeout")

def keyword_fallback() -> str:
    return "Fallback: Please refer to the employee handbook section on Remote Work."

def main() -> None:
    try:
        print(rag_pipeline())
    except Exception as e:
        print("RAG failed:", str(e))
        print(keyword_fallback())

if __name__ == "__main__":
    main()
