FROM python:3.11-slim

WORKDIR /app
COPY pyproject.toml README.md ./
COPY evalops ./evalops
RUN pip install --no-cache-dir .
COPY . .
CMD ["evalops", "--help"]
