FROM python:3.11-slim

RUN pip install --no-cache-dir numpy==1.26.4 pandas==2.2.3 scipy==1.14.1

RUN mkdir -p /root/data /root/results

COPY raman_spectrum.csv /root/data/raman_spectrum.csv
