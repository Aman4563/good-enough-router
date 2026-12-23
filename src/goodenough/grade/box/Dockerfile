# The box that runs model-written code. Nothing is installed at run time: it has no network.
FROM python:3.12-slim@sha256:d348349087e79cfc52b4a3eda389c62ff9cee8f71f01cafb9e0f4e3e7eb70c14
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --require-hashes --only-binary :all: -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt \
    && find /usr/local/lib/python3.12/site-packages -type d -name tests -prune -exec rm -r {} + \
    # Matplotlib's font list, built once here instead of in every run.
    && MPLCONFIGDIR=/opt/matplotlib python -c "import pandas, matplotlib.pyplot" \
    && chmod -R a+rX /opt/matplotlib \
    # The in-memory folder mounted here takes its permissions from this one.
    && mkdir --mode 1777 /work
ENV HOME=/tmp MPLBACKEND=Agg MPLCONFIGDIR=/tmp/matplotlib PYTHONHASHSEED=0
# One processor, so one thread. It also means that numpy leaves no helper threads running.
ENV OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
