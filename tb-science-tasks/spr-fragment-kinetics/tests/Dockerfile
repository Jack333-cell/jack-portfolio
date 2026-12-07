FROM python:3.12-slim

RUN apt-get update && \
    apt-get install -y --no-install-recommends bash findutils && \
    rm -rf /var/lib/apt/lists/*

# verifier tooling (system interpreter)
RUN pip install --no-cache-dir pytest==8.4.1 pytest-json-ctrf==0.3.5

# interpreter for the submitted program: only the packages the instruction lists
RUN python -m venv /opt/analysis-env \
 && /opt/analysis-env/bin/pip install --no-cache-dir numpy==2.1.3 scipy==1.14.1 pandas==2.2.3 matplotlib==3.9.2 \
 && /opt/analysis-env/bin/python -m pip uninstall -y pip setuptools

RUN useradd --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin --uid 1500 runner

# parent directory of the declared artifact
RUN mkdir -p /logs/verifier /app/output

# verifier files baked into the image; the graded data sets are staged world-readable in /grading,
# everything else in /tests (true values included) is root-only
COPY . /tests/
RUN python3 /tests/stage_cases.py /grading \
 && rm -rf /tests/__pycache__ \
 && chmod -R go-rwx /tests
