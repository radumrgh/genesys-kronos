FROM python:3.11-slim

WORKDIR /app

# The CPU build first: otherwise pip installs the default one, with several GB
# of GPU libraries.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu

# The package has to be there when pip installs it.
COPY pyproject.toml README.md ./
COPY village_sim/ ./village_sim/
RUN pip install --no-cache-dir ".[dev]"

COPY tests/ ./tests/
COPY kronos_lab/ ./kronos_lab/
COPY kronos_world/ ./kronos_world/
COPY docs/ ./docs/
COPY *.py *.md LICENSE Dockerfile ./

EXPOSE 5000

CMD ["genesys-kronos-tui"]
