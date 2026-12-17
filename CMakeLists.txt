# radiance-quokka-plugin -- out-of-tree Quokka-40B architecture plugins for Radiance.
#
# Builds against an installed radiance prefix (the stock stilldeadcode/radiance
# image ships one at /opt/radiance):
#
#   cmake -S . -B build -G Ninja -DCMAKE_PREFIX_PATH=/path/to/radiance/prefix
#   ninja -C build
#
# The modules land in build/radiance_home/architectures/.
cmake_minimum_required(VERSION 3.21)
project(radiance_quokka_plugin LANGUAGES CXX)

find_package(radiance REQUIRED)
rad_plugin_defaults()

add_subdirectory(arch/quokka_fp8)
add_subdirectory(arch/quokka_bf16)
