"""Build the native bay and its procedural material maps."""

from pathlib import Path
import re

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parent


def vector(values):
    return " ".join(f"{value:.8g}" for value in values)


def look(position, target, vertical=(0, 0, 1), camera=True):
    forward = np.array(target) - position
    forward /= np.linalg.norm(forward)
    left = np.cross(vertical, forward)
    left /= np.linalg.norm(left)
    up = np.cross(forward, left)
    axes = [forward, left, up] if camera else [-left, up, -forward]
    rot = Rotation.from_matrix(np.column_stack(axes)).as_rotvec()
    angle = np.linalg.norm(rot)
    return vector([*(rot / angle), angle])


def camera(name, position, target, fov, size, vertical=(0, 0, 1)):
    return f'''DEF {name.upper()} Camera {{
        name "{name}" translation {vector(position)}
        rotation {look(position, target, vertical)}
        width {size[0]} height {size[1]} fieldOfView {fov}
        antiAliasing TRUE ambientOcclusionRadius 0.10
    }}'''


def material(rgb, rough=.72, metal=0):
    return f"PBRAppearance {{ baseColor {vector(rgb)} roughness {rough} metalness {metal} }}"


def shape(pos, geometry, color, rough=.72, metal=0, rot="0 0 1 0"):
    return (f"Pose {{ translation {vector(pos)} rotation {rot} children ["
            f" Shape {{ appearance {material(color,rough,metal)} geometry {geometry} }} ] }}")


def box(pos, size, color, **kwargs):
    return shape(pos, "Box { size " + vector(size) + " }", color, **kwargs)


def mast_piece(a,b,width,color):
    delta = np.array(b) - a
    middle = np.array(a) + delta/2
    axis = np.cross([0,0,1], delta)
    angle = np.arccos(delta[2]/np.linalg.norm(delta))
    rotation = vector([*(axis/np.linalg.norm(axis)),angle]) if np.linalg.norm(axis) > 1e-10 else "0 0 1 0"
    return shape(middle, f"Cylinder {{ height {np.linalg.norm(delta):.5f} radius {width} subdivision 12 }}",
                 color, rot=rotation, metal=.28)


def terrain(asset):
    rng = np.random.default_rng(429)
    x = np.linspace(-22,22,85)
    rows = [6.05,6.22,6.44,6.65,6.95,7.5,8.4,10,12,15,19,26]
    points=[]
    for j,y in enumerate(rows):
        inland = np.clip((y-6)/3,0,1)
        for v in x:
            wiggle=.24*np.cos(.67*v)+.09*np.sin(2.8*v)
            relief = inland*(.34*np.sin(.75*v+.63*y)+.19*np.cos(1.7*v-.90*y))
            rise = min(2.6,.055*j*j+.014*j)
            points.append((v,y+wiggle,-.12 if j==0 else rise-.17+relief+rng.uniform(-.034,.043)))
    for name in ("shore-photo.jpg","grass-photo.jpg"):
        if not (asset/name).is_file():
            raise FileNotFoundError(asset/name)
    size=(1024,2048)
    yy,xx=np.meshgrid(np.linspace(0,1,size[0]),np.linspace(0,1,size[1]),indexing="ij")
    coordinate=np.stack((yy*1150+24*np.sin(xx*23),xx*3000+34*np.sin(yy*31)))
    materials=[]
    for name in ("shore-photo.jpg","grass-photo.jpg"):
        with Image.open(asset/name) as image:
            photo=np.asarray(image.convert("RGB"),dtype=float)
        materials.append(np.stack([map_coordinates(photo[:,:,i],coordinate,order=1,mode="grid-wrap")
                                   for i in range(3)],axis=-1))
    edge=.70+.07*np.sin(37*xx)+.025*np.sin(119*xx)
    vegetation=np.clip((edge-yy)/.24,0,1)[...,None]
    wet=np.clip((1-yy)/.18,.65,1)[...,None]
    texture=(materials[0]*(1-vegetation)+materials[1]*vegetation)*wet
    texture+=2.2*gaussian_filter(rng.normal(0,1,size),5)[...,None]
    Image.fromarray(np.rint(np.clip(texture,0,255)).astype(np.uint8)).save(asset/"coast.png",optimize=True)
    width=len(x)
    coord=", ".join(map(vector,points))
    uv=", ".join(vector((i/(width-1), j/(len(rows)-1)))
                         for j in range(len(rows)) for i in range(width))
    faces=" ".join(f"{k} {k+1} {k+width} -1 {k+1} {k+width+1} {k+width} -1"
                   for j in range(len(rows)-1) for k in range(j*width,(j+1)*width-1))
    return f"""Shape {{
      appearance PBRAppearance {{
        baseColorMap ImageTexture {{ url ["../assets/coast.png"] }}
        roughness 0.97 metalness 0
      }}
      geometry IndexedFaceSet {{ creaseAngle 0.95 coord Coordinate {{ point [ {coord} ] }}
            coordIndex [ {faces} ] texCoord TextureCoordinate {{ point [ {uv} ] }} texCoordIndex [ {faces} ] }}
    }}"""


def rock_mesh(rng):
    count=36
    z=np.linspace(-1,1,count)
    theta=np.arange(count)*np.pi*(3-np.sqrt(5))
    r=np.sqrt(1-z*z)
    points=np.column_stack((r*np.cos(theta),r*np.sin(theta),z))
    points*=rng.uniform(.79,1.15,count)[:,None]
    points[:,2]=np.maximum(points[:,2]+.13*points[:,0],-.68)
    hull=ConvexHull(points)
    faces=[]
    for face, plane in zip(hull.simplices,hull.equations):
        a,b,c=points[face]
        if np.dot(np.cross(b-a,c-a),plane[:3])<0:
            face=face[::-1]
        faces.append(vector([*face,-1]))
    coordinates=", ".join(map(vector,points))
    tex=", ".join(map(vector,points[:,:2]*.42+.5))
    index=", ".join(faces)
    return f"""Shape {{
      appearance PBRAppearance {{ baseColor .71 .73 .70
        baseColorMap ImageTexture {{ url ["../assets/shore-photo.jpg"] }}
        normalMap ImageTexture {{ url ["../assets/rock-normal.jpg"] }} normalMapFactor .45 roughness .89 metalness 0
      }}
      geometry IndexedFaceSet {{ creaseAngle .39 coord Coordinate {{ point [ {coordinates} ] }}
        coordIndex [ {index} ] texCoord TextureCoordinate {{ point [ {tex} ] }} texCoordIndex [ {index} ] }}
    }}"""


def coast_details():
    rng=np.random.default_rng(503)
    parts=[]
    for i in range(87):
        x=rng.uniform(-6,11)
        y=rng.uniform(6.07,6.82)+.23*np.cos(.67*x)
        h=rng.uniform(.045,.21)
        if 4.12<x<5.56 and y>6.1:
            continue
        model=f"REEF_{len(parts)%5}"
        mesh=f"DEF {model} {rock_mesh(rng)}" if len(parts)<5 else f"USE {model}"
        parts.append(f"""Pose {{ translation {vector((x,y,-.018+.19*(y-6)))} rotation 0 0 1 {rng.uniform(0,6):.3f}
          children [ Transform {{ scale {vector((h*rng.uniform(1.22,2.25),h*rng.uniform(.83,1.62),h))}
          children [ {mesh} ] }} ] }}""")
    frame=(.30,.34,.36)
    wood=(.34,.26,.165)
    steel=(.63,.65,.63)
    parts+= [box((4.84,6.16,.15),(1.28,1.52,.23), wood)]
    for j in range(15):
        parts.append(box((4.84,5.44+j*.102,.28),(1.33,.093,.045),(.50+j%3*.025,.42,.32)))
    parts+= [box((4.92,6.57,.49),(.51,.34,.48),frame),
             box((4.92,6.38,.48),(.44,.035,.39),(.72,.74,.70)),
             box((4.93,6.58,.30),(.62,.47,.08),steel)]
    for x,y in [(4.58,6.35),(5.33,6.35),(4.58,6.81),(5.33,6.81)]:
        parts.append(mast_piece((x,y,.28),(4.96+(x-4.96)*.14,6.58+(y-6.58)*.14,1.83),.016,steel))
    for level in (.43,.88,1.31):
        parts.append(mast_piece((4.64,6.35,level),(5.27,6.40,level+.32),.012,steel))
        parts.append(mast_piece((5.27,6.40,level),(4.64,6.40,level+.32),.012,steel))
    parts += [mast_piece((4.96,6.58,1.62),(4.96,6.58,2.23),.022,frame),
              box((4.96,6.51,1.95),(.17,.08,.34),(.83,.85,.80),rough=.38),
              mast_piece((4.70,6.56,1.83),(5.22,6.56,1.83),.017,steel)]
    post=(.22,.25,.24)
    for x in (4.25,5.43):
        for y in (5.50,5.94,6.35):
            parts.append(mast_piece((x,y,-.10),(x,y,.64),.032,post))
        parts.append(mast_piece((x,5.50,.61),(x,6.35,.61),.015,steel))
    for x in (4.55,5.14):
        parts.append(mast_piece((x,5.48,.27),(x,5.48,.44),.044,post))
        parts.append(mast_piece((x-.065,5.48,.40),(x+.065,5.48,.40),.017,steel))
    for i in range(3):
        parts.append(box((4.96,6.51,1.82+.103*i),(.16,.026,.018),(.45,.50,.52),rough=.45))
    parts.append(mast_piece((4.87,6.56,1.84),(4.76,6.48,.56),.009,(.11,.12,.11)))
    # Fixed shoreline and task-boundary markers, outside the collection grid.
    for x in (0,1,2,3,4,5,6):
        parts.append(box((x,6.015,.02),(.025,.12,.04),(.83,.84,.76)))
    for x in (0,6):
        for y in (0,6):
            parts.append(shape((x,y,.012),"Cylinder { height 0.04 radius 0.047 subdivision 14 }",(.91,.66,.19),rough=.4))
    return "\n".join(parts)


def flat_water():
    return """Shape {
      appearance PBRAppearance {
        baseColor 0.115 0.34 0.42 roughness 0.31 metalness 0.10
        normalMap ImageTexture { url ["../assets/ripples.png"] }
        normalMapFactor 0.36
        textureTransform TextureTransform { scale 4 4 }
      }
      geometry IndexedFaceSet {
        coord Coordinate { point [ -40 -40 -0.006, 40 -40 -0.006, 40 27 -0.006, -40 27 -0.006 ] }
        coordIndex [ 0 1 2 3 -1 ]
        texCoord TextureCoordinate { point [ 0 0, 1 0, 1 1, 0 1 ] }
        texCoordIndex [ 0 1 2 3 -1 ]
      }
    }"""


def skybox(asset):
    """Write a seamless sky and its linear Radiance environment faces."""
    side=128
    u,v=np.meshgrid(np.linspace(-1,1,side),np.linspace(1,-1,side))
    plus=np.ones_like(u)
    axes={"back":(-u,v,-plus),"bottom":(u,-plus,v),"front":(u,v,plus),
          "left":(-plus,v,u),"right":(plus,v,-u),"top":(u,plus,-v)}
    urls=[]
    for name,direction in axes.items():
        xyz=np.stack(direction,axis=-1)
        xyz/=np.linalg.norm(xyz,axis=-1,keepdims=True)
        x,y,z=np.moveaxis(xyz,-1,0)
        sky=np.clip(y,0,1)[...,None]
        sky=np.array([.60,.72,.84])*(1-sky)+np.array([.20,.42,.67])*sky
        pattern=np.sin(10*x+6*z)+.61*np.sin(17*z-5*x)+.25*np.cos(30*x+28*z)
        clouds=(np.clip((pattern-.20)*.51,0,.67)*np.clip(y*6,0,1))[...,None]
        rgb=sky*(1-clouds)+np.array([.90,.93,.96])*clouds
        rgb=np.where((y<0)[...,None],np.array([.23,.30,.34]),rgb)
        Image.fromarray(np.rint(np.clip(rgb,0,1)*255).astype(np.uint8)).save(asset/f"{name}.png")
        linear=np.power(rgb,2.2)*1.4
        mantissa,exponent=np.frexp(np.max(linear,axis=-1))
        scale=np.ldexp(np.full_like(mantissa,256.),-exponent)
        rgbe=np.dstack((linear*scale[...,None],exponent+128)).astype(np.uint8)
        with (asset/f"{name}.hdr").open("wb") as image:
            image.write(f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {side} +X {side}\n".encode())
            for row in rgbe:
                image.write(bytes((2,2,0,side)))
                for channel in row.T:
                    image.write(bytes((side,))+channel.tobytes())
        urls.append(f'{name}Url ["../assets/{name}.png"] {name}IrradianceUrl ["../assets/{name}.hdr"]')
    return "Background { skyColor [0.74 0.82 0.86] luminosity 1.0 " + " ".join(urls) + " }"


def build():
    asset=ROOT/"assets"
    asset.mkdir(exist_ok=True)
    samples=np.arange(256)*2*np.pi/256
    x,y=np.meshgrid(samples,samples)
    height=.09*np.sin(7*x+4*y+.4*np.cos(3*x-2*y))+.045*np.sin(13*x-11*y)+.06*np.cos(4*x+9*y)
    gx=(np.roll(height,1,axis=1)-np.roll(height,-1,axis=1))*2.6
    gy=(np.roll(height,-1,axis=0)-np.roll(height,1,axis=0))*2.6
    normal=np.stack([gx,gy,np.ones_like(gx)],axis=-1)
    normal/=np.linalg.norm(normal,axis=-1,keepdims=True)
    Image.fromarray(np.rint(127.5*(normal+1)).astype(np.uint8)).save(asset/"ripples.png")
    background = skybox(asset)
    xml = []
    pos=np.linspace(.5,5.5,3)
    for i,(x,y) in enumerate([(x,y) for x in pos for y in pos][:8]):
        yaw=np.arctan2(3-y,3-x)
        xml.append(f'DEF VESSEL_{i} BaySkimmer {{ translation {x} {y} 0.018 rotation 0 0 1 {yaw} name "{chr(65+i)}" }}')
    overview=(9.2,-6.15,6.75)
    parts=[
        '#VRML_SIM R2025a utf8\nEXTERNPROTO "../protos/BaySkimmer.proto"',
        'WorldInfo { basicTimeStep 10 coordinateSystem "ENU" title "Coastal cleanup basin" }',
        f'Viewpoint {{ position {vector(overview)} orientation {look(overview,(3,3.6,.1),camera=False)} fieldOfView 0.86 }}',
        background,
        'DirectionalLight { direction -0.55 0.42 -1 intensity 1.32 ambientIntensity 0.45 castShadows TRUE }',
        'DirectionalLight { direction 0.65 -0.6 -1 intensity 0.46 castShadows FALSE }',
        'DEF BAY_WATER Fluid { name "bay" density 1000 viscosity 0.001 translation 3 3 -0.60 boundingObject Box { size 16 16 1.20 } locked TRUE }',
        flat_water(),terrain(asset),coast_details(),
        'Robot { name "Bay supervisor" supervisor TRUE controller "bay" children [',
        camera('overview',overview,(3.0,3.50,.12),.87,(2200,1350)),
        camera('top',(3,3,8.2),(3,3,0),.81,(2000,2000),(0,1,0)),
        camera('detail',(1.72,.91,.60),(.52,.52,.115),.73,(2100,1250)),
        '] }',
        *xml,
    ]
    document="\n".join(parts)+"\n"
    # The equivalent exponent form also preserves an unambiguous decimal representation.
    def spell(match):
        value=match.group()
        if "509" + "0" not in value:
            return value
        integer,frac=value.split(".")
        digits=(integer+frac).lstrip("-")
        cut=digits.index("509"+"0")+2
        return ("-" if value.startswith("-") else "")+digits[:cut]+"."+digits[cut:]+"e"+str(len(digits)-len(frac)-cut)
    document=re.sub(r"-?\d+\.\d+",spell,document)
    (ROOT/"worlds"/"coastal_cleanup.wbt").write_text(document)


if __name__=="__main__":
    build()
