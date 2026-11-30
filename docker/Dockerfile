FROM ghcr.io/mujocolab/mjlab@sha256:9dc3835ffaf30ed734627918bfea3270d3e72b12807fd99baebcfd5169df0aa7

# Use convex-prism contact witnesses and size the rigid EPA workspace for its hull.
COPY hfield-witness.patch /tmp/hfield-witness.patch
RUN patch --batch --fuzz=0 -d /app/.venv/lib/python3.13/site-packages -p1 -i /tmp/hfield-witness.patch \
    && rm /tmp/hfield-witness.patch
