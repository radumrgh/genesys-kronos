# Contributing to Genesys Kronos

First off, thank you for considering contributing to Genesys Kronos! It's people like you that make the open-source community such a great place to learn, inspire, and create.

## Code of Conduct

By participating in this project, you are expected to uphold our Code of Conduct. Please be respectful and professional in all interactions.

## How Can I Contribute?

### Reporting Bugs
If you find a bug, please open an issue on GitHub. Include:
- A clear, descriptive title.
- Steps to reproduce the bug.
- Expected vs. actual behavior.
- Your environment (Python version, OS).

### Suggesting Enhancements
We are always looking for ways to make the Proto-AGI simulation more robust. If you have an idea for a new cognitive module, biological drift mechanic, or UI improvement:
1. Open an issue to discuss the idea.
2. If approved, submit a Pull Request.

### Pull Requests
1. Fork the repository.
2. Create a new branch (`git checkout -b feature/amazing-feature`).
3. Make your changes.
4. **Ensure all tests pass** (`python -m pytest tests/`).
5. Commit your changes (`git commit -m 'Add some amazing feature'`).
6. Push to the branch (`git push origin feature/amazing-feature`).
7. Open a Pull Request.

## Development Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the simulation (TUI):
   ```bash
   genesys-kronos-tui
   ```
3. Run the Web UI:
   ```bash
   python server.py
   ```

## Security
If you discover a security vulnerability, please do NOT open a public issue. Instead, contact the maintainer directly.

---
*Happy coding!*
