FROM python:3.12-slim-bookworm

# verifier tooling (system interpreter only)
RUN pip install --no-cache-dir pytest==8.4.1 pytest-json-ctrf==0.3.5

# interpreter for the submitted program: exactly the stated packages
RUN python3 -m venv /opt/analysis-env \
 && /opt/analysis-env/bin/pip install --no-cache-dir numpy==2.1.3 scipy==1.14.1 pandas==2.2.3 matplotlib==3.9.2 \
 && /opt/analysis-env/bin/pip uninstall -y pip setuptools

RUN useradd --create-home --shell /usr/sbin/nologin runner
RUN mkdir -p /logs/verifier /app

COPY . /tests
RUN chmod -R go-rwx /tests && chmod 0755 /tests/test.sh
