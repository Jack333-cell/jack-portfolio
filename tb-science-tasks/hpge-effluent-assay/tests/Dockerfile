FROM python:3.11-slim

# Verifier tooling (system interpreter) and a separate interpreter for the submitted program that has only
# the packages stated in the instruction.
RUN pip install --no-cache-dir pytest==8.4.1 pytest-json-ctrf==0.3.5 \
 && python -m venv /opt/analysis-env \
 && /opt/analysis-env/bin/pip install --no-cache-dir numpy==2.1.3 scipy==1.14.1 pandas==2.2.3 matplotlib==3.9.2 \
 && /opt/analysis-env/bin/pip uninstall -y pip setuptools \
 && useradd --create-home --shell /usr/sbin/nologin runner \
 && mkdir -p /logs/verifier /app /app/output /grading /runs

COPY . /tests/

# held-out lots: readable by the program, expected values readable by root only
RUN HPGE_DATA_SRC=/tests/heldout_data /opt/analysis-env/bin/python /tests/heldout/build.py /grading /tests/heldout_expected.json \
 && chmod -R a+rX /grading \
 && chmod 700 /tests \
 && chmod 755 /runs \
 && chmod +x /tests/test.sh
