FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy dependency files first for better caching
COPY pyproject.toml .
COPY README.md .

# Install Python dependencies
RUN pip install --no-cache-dir -e ".[dev]"
RUN pip install --no-cache-dir torch --extra-index-url https://download.pytorch.org/whl/cpu

# Copy application code
COPY village_sim/ ./village_sim/
COPY tests/ ./tests/
COPY web_ui/ ./web_ui/
COPY plan.md .
COPY AGENTS.md .
COPY TECHNICAL_README.md .
COPY PROJECT_ARCHITECTURE.md .
COPY main.py .
COPY cli.py .
COPY tui.py .
COPY server.py .
COPY run_benchmark.py .

# Create data directory
RUN mkdir -p data/benchmarks

# Expose port for Web UI server
EXPOSE 5000

# Default command runs the TUI
CMD ["genesys-kronos-tui"]
