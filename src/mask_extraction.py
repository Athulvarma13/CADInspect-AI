import cv2 
import numpy as np

def extract_parts(mask_image,parts):
    red_channel=mask_image[:,:,2]
    extracted_parts=[]
    for part in parts:
        name=part["Name"]
        stencil=part["StencilValue"]

        binary_mask=np.where(
            red_channel==stencil,255,0

        ).astype(np.uint8)
        area=cv2.countNonZero(binary_mask)

        if area==0:
            bounding_box=None
            visible=False
        else:
            bounding_box = cv2.boundingRect(binary_mask)
            visible = True

            extracted_parts.append({
            "name": name,
            "stencil": stencil,
            "mask": binary_mask,
            "area": area,
            "bounding_box": bounding_box,
            "visible": visible
        })

    return extracted_parts    