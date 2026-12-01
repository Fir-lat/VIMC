#!/bin/sh
# Run the same x86-64 Unity player and llvmpipe renderer as the Linux experiment.
set -eu
instance=${VIMC_LIMA_INSTANCE:-vimc-warren}
brew install lima qemu lima-additional-guestagents
if limactl list --format '{{.Name}}' | grep -Fxq "$instance"; then
    limactl start --tty=false "$instance"
else
    limactl start --tty=false --name="$instance" --vm-type=qemu --arch=x86_64 \
        --cpus=4 --memory=5 --disk=15 \
        --set '.containerd.user = false | .containerd.system = false | .vmOpts.qemu.cpuType.x86_64 = "Haswell-noTSX"' template:debian-12
fi
