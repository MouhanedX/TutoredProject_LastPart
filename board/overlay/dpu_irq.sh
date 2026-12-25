#!/bin/bash
# DPU interrupt for XRT (see dpu_irq.dts). Called by run.sh, as root:
#   dpu_irq.sh off   before the bitstream is (re)loaded: removes the interrupt controller node (its registers are in the PL)
#   dpu_irq.sh on    after the bitstream is loaded: adds the controller, gives zocl its interrupts, and installs the
#                    xclbin without its bitstream section, so that loading it never reprograms the PL under the controller
# Without this XRT polls the DPU (kernel thread kds_poll, about 35 % of one core). A reboot removes everything.
cd "$(dirname "$0")"
O=/sys/kernel/config/device-tree/overlays/dpu_irq
Z=/sys/bus/platform/drivers/zocl-drm
U=/sys/bus/platform/drivers/uio_pdrv_genirq
FABRIC=a0000000.fabric  # PYNQ's generic interrupt device on the same PL interrupt line; unused by this project

zocl_rebind() {
  echo axi:zyxclmm_drm > $Z/unbind 2>/dev/null
  echo axi:zyxclmm_drm > $Z/bind
}

case "$1" in
  off)
    [ -d $O ] || exit 0
    echo axi:zyxclmm_drm > $Z/unbind 2>/dev/null
    rmdir $O
    echo axi:zyxclmm_drm > $Z/bind
    [ -e $U/$FABRIC ] || echo $FABRIC > $U/bind 2>/dev/null
    ;;
  on)
    [ -d $O ] && { echo "dpu_irq: already on"; exit 0; }
    [ "$(cat /sys/class/fpga_manager/fpga0/state)" = operating ] || { echo "dpu_irq: the PL is not programmed"; exit 1; }
    [ -e $U/$FABRIC ] && echo $FABRIC > $U/unbind
    mkdir $O && cat dpu_irq.dtbo > $O/dtbo
    [ "$(cat $O/status)" = applied ] || { echo "dpu_irq: overlay not applied"; rmdir $O; exit 1; }
    xclbinutil --input /usr/lib/dpu.xclbin --remove-section BITSTREAM --output /tmp/dpu_nobit.xclbin --force >/dev/null 2>&1 &&
      cp /tmp/dpu_nobit.xclbin /usr/lib/dpu.xclbin
    zocl_rebind
    ;;
  *)
    echo "usage: $0 on|off"; exit 2
    ;;
esac
