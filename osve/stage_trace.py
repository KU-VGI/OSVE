"""Small display assets and frame identities for the real stage-demo tensors."""
import hashlib
import json
import math
from pathlib import Path

from PIL import Image
import torch

from .tiling import pad_sequence_1d


def make_preview(folder: Path, key, frames, noise):
    noise_bytes=noise.detach().cpu().contiguous().numpy().tobytes()
    digest=hashlib.sha256(noise_bytes).hexdigest()
    identity=hashlib.sha256((json.dumps(key)+digest+'preview-v1').encode()).hexdigest()
    output=folder/identity;output.mkdir(parents=True,exist_ok=True)
    manifest=output/'preview.json'
    if manifest.exists():return json.loads(manifest.read_text())
    size=128;columns=10;rows=math.ceil(len(frames)/columns)
    source_atlas=Image.new('RGB',(size*columns,size*rows))
    noise_atlas=Image.new('L',(size*columns,size*rows))
    # A shared display range preserves comparisons across frames and channels.
    # This is a visualization of all four latent channels, never a VAE decode.
    scale=max(float(torch.quantile(noise.detach().cpu().float().abs().flatten(),.995)),1e-6)
    values=((noise.detach().cpu().float()/scale+1)*127.5).clamp(0,255).byte().numpy()
    for i,frame in enumerate(frames):
        pixels=((frame.detach().cpu().float().clamp(-1,1)+1)*127.5).byte().permute(1,2,0).numpy()
        source_atlas.paste(Image.fromarray(pixels).resize((size,size),Image.Resampling.LANCZOS),
                           ((i%columns)*size,(i//columns)*size))
        # Channel order: 0/1 on top, 2/3 below; native 64x64 pixels per channel.
        for channel in range(4):
            noise_atlas.paste(Image.fromarray(values[i,channel]),
                ((i%columns)*size+(channel%2)*64,(i//columns)*size+(channel//2)*64))
    source_atlas.save(output/'source.jpg',quality=88)
    noise_atlas.save(output/'noise.png')
    result={'id':identity,'frames':len(frames),'columns':columns,'tile_size':size,
        'source_url':f'/inversion-previews/{identity}/source.jpg',
        'noise_url':f'/inversion-previews/{identity}/noise.png',
        'noise_sha256':digest,'noise_shape':list(noise.shape),'display_limit':scale,
        'display_mapping':'All 4 latent channels in a 2x2 grayscale tile; shared symmetric 99.5% absolute-value scale.'}
    manifest.write_text(json.dumps(result,indent=2)+'\n')
    return result


def make_window_trace(count,window,stride,start_frame):
    """Apply the exact same reflection and tail padding as sliding generation."""
    pad=(window-stride)//2
    ordered=torch.arange(count).roll(-start_frame)
    padded=pad_sequence_1d(ordered,pad,'reflect')
    windows=[]
    needed=(math.ceil(count/stride)-1)*stride+window
    if len(padded)<needed:
        padded=torch.cat([padded,padded[-1:].repeat(needed-len(padded))])
    for i,offset in enumerate(range(0,count,stride)):
        keep_count=min(stride,count-offset)
        windows.append({'index':i,'offset':offset,
            'input_frames':padded[offset:offset+window].tolist(),
            'keep_frames':ordered[offset:offset+keep_count].tolist(),
            'keep_positions':list(range(pad,pad+keep_count))})
    return {'window':window,'stride':stride,'pad':pad,'start_frame':start_frame,
            'sequence':padded.tolist(),'frame_count':count,'windows':windows}
