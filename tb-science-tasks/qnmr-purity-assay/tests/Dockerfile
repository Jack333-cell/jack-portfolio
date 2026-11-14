FROM python:3.11-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends bash findutils && \
    rm -rf /var/lib/apt/lists/*

# verifier tooling (pinned) in the system interpreter
RUN pip install --no-cache-dir pytest==8.4.1 pytest-json-ctrf==0.3.5

# separate, isolated interpreter for the submitted analyze.py: only the packages the
# instruction names (and their own dependencies); pip and setuptools are removed, and the
# verifier tooling above is not visible from it
RUN python3 -m venv /opt/analysis-env && \
    /opt/analysis-env/bin/pip install --no-cache-dir numpy==2.1.3 scipy==1.14.1 pandas==2.2.3 matplotlib==3.9.2 && \
    /opt/analysis-env/bin/pip uninstall -y pip setuptools && \
    chmod -R a+rX /opt/analysis-env

RUN mkdir -p /logs/verifier /app /app/output && useradd -m -u 1000 runner

COPY . /tests/
RUN chmod +x /tests/test.sh && \
    /opt/analysis-env/bin/python3 /tests/heldout/build.py /grading && \
    chmod -R a+rX /grading && mkdir -p /grading_work && \
    chown -R root:root /tests && chmod -R go-rwx /tests
