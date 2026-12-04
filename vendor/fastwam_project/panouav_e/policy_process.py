# PanoUAV-E adaptation
"""PanoUAV-E adaptation: keep CARLA Python 3.10 separate from model environments."""
from pathlib import Path
import json,subprocess,tempfile
import numpy as np
from .runtime import ROOT,config_for,selected_checkpoint
from .dataset import policy_observation


class PolicyProcess:
    def __init__(self,name,selection=None,*,allow_mini=False,observation='erp'):
        self.selection=selected_checkpoint(name,selection,allow_mini=allow_mini,observation=observation)
        cfg=config_for(name)
        self.action_horizon=int(cfg['action']['horizon'])
        self.temp=tempfile.TemporaryDirectory(prefix='panouav-policy-')
        self.directory=Path(self.temp.name)
        selection_path=self.directory/'selection.json'
        selection_path.write_text(json.dumps(self.selection))
        cmd=[cfg['model']['python'],str(ROOT/'tools/panouav_policy_worker.py'),'--model',name,
             '--selection',str(selection_path),'--observation',observation,'--directory',str(self.directory)]
        if allow_mini:cmd.append('--allow-mini')
        self.process=subprocess.Popen(cmd,cwd=ROOT,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
        message=self._read()
        if message.get('status')!='ready':raise RuntimeError(message)

    def _read(self):
        while True:
            line=self.process.stdout.readline()
            if not line:raise RuntimeError(f'Policy worker exited: {self.process.poll()}')
            if line.startswith('PANO_RESULT '):
                value=json.loads(line[len('PANO_RESULT '):])
                if 'error' in value:raise RuntimeError(value['error'])
                return value

    def __call__(self,samples):
        if len(samples)!=1:raise ValueError('Closed-loop worker takes one observation')
        s=policy_observation(samples[0]);path=self.directory/'observation.npz'
        np.savez(path,images=s['images'],state=s['state'],language=np.array(s['language']),
                 initial_target=np.array(json.dumps(s.get('initial_target'))),
                 **({'reference_image':s['reference_image']} if 'reference_image' in s else {}))
        self.process.stdin.write(json.dumps({'observation':str(path)})+'\n');self.process.stdin.flush()
        pred=np.asarray(self._read()['prediction'],dtype=np.float32)
        if pred.shape!=(1,self.action_horizon,3) or not np.isfinite(pred).all():raise ValueError('Invalid worker prediction')
        return pred

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:self.process.terminate();self.process.wait(timeout=10)
        self.temp.cleanup()
