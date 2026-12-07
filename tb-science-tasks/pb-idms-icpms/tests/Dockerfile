FROM python:3.12-slim

# verifier tooling (system interpreter)
RUN pip install --no-cache-dir pytest==8.4.1 pytest-json-ctrf==0.3.5

# interpreter for the submitted program: only the packages the instruction lists
RUN python -m venv /opt/analysis-env \
 && /opt/analysis-env/bin/pip install --no-cache-dir numpy==2.1.3 scipy==1.14.1 pandas==2.2.3 matplotlib==3.9.2 \
 && /opt/analysis-env/bin/python -m pip uninstall -y pip setuptools

RUN useradd --create-home --uid 1500 runner

RUN mkdir -p /logs/verifier /app

# verifier files baked into the image
COPY . /tests/

# graded lots (shipped + three held-out samples) are generated here; truth files are root-only
RUN /opt/analysis-env/bin/python /tests/heldout/build.py /grading \
 && rm -rf /tests/__pycache__ /tests/heldout/__pycache__ \
 && chmod -R go-rwx /tests
