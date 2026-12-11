#!/bin/bash
# runpod_setup.sh <host> <port> <list p#>: install the MACE stack (pins of container B, torch 2.8.0+cu128 of the
# runpod-torch-v280 template), upload the bundle, start pod_worker.sh <list> detached.
H=$1; P=$2; L=$3; K=~/.runpod/ssh/runpodctl-ssh-key; B=/var/tmp/jjlee-pah/spherex_s1/runpod_bundle
S="ssh -i $K -o StrictHostKeyChecking=accept-new -o ConnectTimeout=30 -p $P root@$H"
$S 'echo "torch==2.8.0+cu128" > /tmp/c.txt; pip install -q --break-system-packages -c /tmp/c.txt mace-torch==0.3.17 e3nn==0.4.4 ase==3.29.0 numpy==2.1.0 matscipy==1.3.1 >/tmp/pip.log 2>&1; python -c "import torch,mace,importlib.metadata as m;print(torch.__version__,m.version(\"mace-torch\"),torch.cuda.get_device_name())"' || exit 1
rsync -rlt -e "ssh -i $K -p $P" $B/ root@$H:/workspace/b/ || exit 1
$S "cd /workspace/b; setsid nohup bash pod_worker.sh $L > w_$L.log 2>&1 < /dev/null & disown; sleep 5; cat w_$L.log"
