"""
Legacy entrypoint now forwarding to the unified jwwebscraper CLI.
Use: python -m jwwebscraper.cli <command>
"""

from jwwebscraper.cli import main

if __name__ == "__main__":
    main()
