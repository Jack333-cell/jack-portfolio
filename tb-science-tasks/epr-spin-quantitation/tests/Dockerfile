FROM python:3.12-slim-bookworm
# verifier tooling (system interpreter only)
RUN pip install --no-cache-dir pytest==8.4.1 pytest-json-ctrf==0.3.5
# interpreter for the submitted program: only the stated packages
RUN python3 -m venv /opt/analysis-env \
 && /opt/analysis-env/bin/pip install --no-cache-dir numpy==2.1.3 scipy==1.14.1 pandas==2.2.3 matplotlib==3.9.2 \
 && /opt/analysis-env/bin/python3 -m pip uninstall -y pip \
 && ! /opt/analysis-env/bin/python3 -c "import setuptools" 2>/dev/null
RUN useradd --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin runner
RUN mkdir -p /logs/verifier /app
COPY . /tests
# graded measurement sets: data world-readable, truth root-only;
# /app/data is the shipped set (byte copy of the agent's /app/data), read-only
RUN OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 /opt/analysis-env/bin/python3 /tests/heldout/build.py /grading \
 && chmod -R a+rX /grading && chmod 600 /grading/*/expected.json && chmod 700 /tests \
 && find /tests -name __pycache__ -prune -exec rm -rf {} + \
 && rm -rf /app/data && cp -r /grading/shipped/data /app/data \
 && chown -R root:root /app/data && chmod 755 /app /app/data && chmod 644 /app/data/*
