import io
import cv2
import numpy as np
from PIL import Image, ImageOps

def decode_qr(content):
    if len(content)>10*1024*1024:
        raise ValueError('Image must be smaller than 10 MB.')
    try:
        with Image.open(io.BytesIO(content)) as original:
            if original.width*original.height>20_000_000:
                raise ValueError('Image exceeds 20 megapixels. Resize it first.')
            img=ImageOps.exif_transpose(original).convert('RGB')
            img.thumbnail((1800,1800))
            arr=cv2.cvtColor(np.array(img),cv2.COLOR_RGB2GRAY)
    except (OSError, Image.DecompressionBombError) as e:
        raise ValueError('Could not read this image.') from e
    detector=cv2.QRCodeDetector()
    for variant in (arr, cv2.copyMakeBorder(arr,40,40,40,40,cv2.BORDER_CONSTANT,value=255)):
        ok, decoded, _, _=detector.detectAndDecodeMulti(variant)
        found=list(dict.fromkeys(x for x in decoded if x)) if ok else []
        if found: return found
        text, _, _=detector.detectAndDecode(variant)
        if text: return [text]
    raise ValueError('No readable QR code found. Include all four corners, avoid glare and try a closer photo.')
