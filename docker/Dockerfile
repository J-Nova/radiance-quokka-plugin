# Out-of-tree engine image: stock radiance 2.10.1 + the quokka architecture plugins.
#
# The plugin sources build against the installed headers/cmake package inside the
# stock image, so no full radiance rebuild is needed.
#
#   docker build -t juupp/radiance:2.10.1-quokka .
#
# (quokka_fp8.so -- claims quokka/fp8_e4m3 and quokka/w8a8_fwht128 -- is the one
# needed to serve the IQ8R export; quokka_bf16.so is included as well.)

FROM stilldeadcode/radiance:2.10.1 AS engine

FROM debian:bookworm-slim AS build
RUN apt-get update \
    && apt-get install -y --no-install-recommends cmake ninja-build g++ \
    && rm -rf /var/lib/apt/lists/*
COPY --from=engine /opt/radiance/include /opt/radiance/include
COPY --from=engine /opt/radiance/lib /opt/radiance/lib
COPY . /src
RUN cmake -S /src -B /build -G Ninja -DCMAKE_PREFIX_PATH=/opt/radiance \
    && ninja -C /build -k 0

FROM stilldeadcode/radiance:2.10.1
COPY --from=build /build/radiance_home/architectures/quokka_fp8.so \
                  /build/radiance_home/architectures/quokka_bf16.so \
                  /opt/radiance/share/radiance/architectures/
