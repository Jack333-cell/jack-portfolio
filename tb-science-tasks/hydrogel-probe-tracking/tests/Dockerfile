FROM python:3.13-slim-bookworm

# Verifier tooling (system interpreter only)
RUN pip install --no-cache-dir pytest==8.4.1 pytest-json-ctrf==0.3.5

# Interpreter for the submitted program: only the four stated packages and their dependencies
RUN python -m venv /opt/analysis-env \
    && /opt/analysis-env/bin/pip install --no-cache-dir numpy==2.1.3 scipy==1.14.1 pandas==2.2.3 matplotlib==3.9.2 \
    && /opt/analysis-env/bin/pip uninstall -y pip setuptools

RUN useradd --no-create-home --uid 1500 --shell /usr/sbin/nologin runner

RUN mkdir -p /logs/verifier /app

COPY . /tests

# Build the graded recordings (shipped + three held-out) and lock down the verifier files
RUN OMP_NUM_THREADS=1 /opt/analysis-env/bin/python /tests/heldout/build.py /grading \
    && chmod 711 /grading && chmod -R a+rX /grading/cases && chmod 600 /grading/truth.json \
    && chmod -R go-rwx /tests
