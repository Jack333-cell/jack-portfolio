FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && \
    apt-get install -y --no-install-recommends bash python3 python3-pip findutils && \
    rm -rf /var/lib/apt/lists/*

# Same interpreter and packages as the agent environment; nothing is installed at trial time.
RUN pip3 install --no-cache-dir --break-system-packages \
    numpy==1.26.4 \
    scipy==1.13.1 \
    pandas==2.2.2 \
    pytest==8.4.1 \
    pytest-json-ctrf==0.3.5

# Parent directories for declared artifacts and verifier logs; unprivileged user for analyze.py
RUN mkdir -p /root/results /logs/verifier /app && useradd -m -u 1001 runner

COPY . /tests/

# Grading titrations (shipped + held-out) generated at build; verifier files then root-only
RUN chmod +x /tests/test.sh && python3 /tests/heldout/build.py /grading && chmod -R a+rX /grading && \
    mkdir -p /grading_work && chown -R root:root /tests && chmod -R go-rwx /tests
