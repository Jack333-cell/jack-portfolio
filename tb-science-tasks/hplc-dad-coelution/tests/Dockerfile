FROM python:3.11-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends bash && \
    rm -rf /var/lib/apt/lists/*

# verifier tooling (pinned) and the same scientific stack as the agent image,
# so the submitted analyze.py runs here exactly as it ran there
RUN pip install --no-cache-dir pytest==8.4.1 pytest-json-ctrf==0.3.5 \
    numpy==2.1.3 scipy==1.14.1 pandas==2.2.3 matplotlib==3.9.2

RUN mkdir -p /logs/verifier /app /app/output && useradd -m -u 1000 runner

COPY . /tests/
RUN chmod +x /tests/test.sh && \
    python3 /tests/heldout/build.py /grading && \
    chmod -R a+rX /grading && mkdir -p /grading_work && \
    chown -R root:root /tests && chmod -R go-rwx /tests
