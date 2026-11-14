# Image in which the original harness (olmocr/bench/benchmark.py) scores a candidate.
#
# It starts from the Harbor task image, so Chromium, fonts and every package the test
# classes use are the ones the Harbor verifier runs with. Three packages are added
# because benchmark.py imports them and the task image does not have them: pypdf
# (page count check), numpy (bootstrap interval) and pillow (imported by the HTML
# report module). The test classes do not use them.
ARG TASK_IMAGE
FROM ${TASK_IMAGE}

RUN pip install pypdf==7.1.0 numpy==2.4.6 pillow==13.0.0
