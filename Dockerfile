ARG BASE_IMAGE=python:3.11.2-slim-bullseye
FROM ${BASE_IMAGE}
WORKDIR /opt/lexibeam
COPY lexibeam lexibeam
COPY examples examples
RUN python3 -c 'import sys; assert sys.version_info[:3] == (3, 11, 2)' && python3 -m compileall -q lexibeam examples
CMD ["python3", "-B", "-m", "examples.late_lattice"]
