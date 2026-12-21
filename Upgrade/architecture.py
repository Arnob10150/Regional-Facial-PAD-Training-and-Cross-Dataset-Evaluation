"""Programmatic vector schematic. No bitmap assets or external drawings."""
from pathlib import Path
import math
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from matplotlib import get_data_path
FOLDER=Path(__file__).resolve().parent/'figures'
FOLDER.mkdir(exist_ok=True)
def render():
    W,H=1150,708
    for key,suffix in [('Diagram',''),('DiagramBold','-Bold')]:
        pdfmetrics.registerFont(TTFont(key,str(Path(get_data_path())/'fonts'/'ttf'/('DejaVuSans'+suffix+'.ttf'))))
    cv=Canvas(str(FOLDER/'02_architecture.pdf'),pagesize=(W,H),initialFontName='Diagram')
    cv.setTitle('Shared image encoder, class response and regional classification')
    ink='#102d43';muted='#506475'
    blue='#296390';plum='#7b4781';green='#197360';rust='#a44831'
    def rect(x,y,w,h,fill='white',stroke=None,r=5,sw=1):
        cv.setLineWidth(sw)
        cv.setFillColor(HexColor(fill if fill!='white' else '#ffffff'))
        if stroke:cv.setStrokeColor(HexColor(stroke))
        cv.roundRect(x,H-y-h,w,h,r,fill=1,stroke=bool(stroke))
    def txt(x,y,text,size=12,b=False,color=ink,align='center'):
        font='DiagramBold' if b else 'Diagram'
        size*=.92
        cv.setFont(font,size);cv.setFillColor(HexColor(color))
        for j,t in enumerate(text.split('|')):
            fn={'center':cv.drawCentredString,'left':cv.drawString,'right':cv.drawRightString}[align]
            fn(x,H-y-size*j*1.14,t)
    def line(points,color=muted,arrow=True,width=1.05):
        cv.setLineWidth(width);cv.setStrokeColor(HexColor(color))
        for (x,y),(u,v) in zip(points,points[1:]):cv.line(x,H-y,u,H-v)
        if arrow:
            a=math.atan2(v-y,u-x)
            for t in (-.48,.48):cv.line(u,H-v,u-5*math.cos(a+t),H-v+5*math.sin(a+t))
    def block(x,y,w,h,text,col,sz=12):
        rect(x,y,w,h,stroke=col)
        txt(x+w/2,y+h/2+sz*.33-text.count('|')*sz*.57,text,sz,True,col)
    def panel(x,y,w,h,title,col,bg):
        rect(x,y,w,h,bg,col,9,.9)
        rect(x,y,w,34,col,r=8);rect(x,y+19,w,15,col,r=0)
        txt(x+12,y+22,title,14,True,'#ffffff','left')
    def planes(x,y):
        for j in range(4):
            k=x+j*11
            p=cv.beginPath();p.moveTo(k,H-y-10);p.lineTo(k+15,H-y);p.lineTo(k+15,H-y-39);p.lineTo(k,H-y-49);p.close()
            cv.setFillColor(HexColor(['#194665','#3877a6','#6ea8c8','#add7e3'][j]))
            cv.setStrokeColor(HexColor('#ffffff'));cv.drawPath(p,fill=1,stroke=1)
    def vector(x,y,w,h,cols=8):
        for i in range(cols):
            rect(x+w*i/cols,y,w/cols-.8,h,['#28588d','#387db1','#55a4be','#74b999','#b5cc8a','#f0ce71','#ec9956','#bb5441'][i%8],r=.5)
    panel(3,3,202,448,'1   Aligned input',blue,'#f0f6fb')
    panel(217,3,302,448,'2   Full-face attention',plum,'#faf4fb')
    panel(531,3,409,448,'3   Seven regional branches',green,'#edf8f4')
    panel(952,3,195,448,'4   Decision',rust,'#fff5ed')
    # Analytic line drawing illustrating the seven regions.
    cv.setStrokeColor(HexColor(blue));cv.setLineWidth(1.5)
    cv.ellipse(46,H-194,161,H-51)
    for x in (80,127):
        cv.bezier(x-17,H-114,x-8,H-104,x+8,H-104,x+17,H-114)
        cv.bezier(x-17,H-114,x-8,H-122,x+8,H-122,x+17,H-114)
        cv.circle(x,H-113,3)
    cv.bezier(85,H-158,92,H-165,115,H-165,122,H-158)
    line([(103,114),(98,139),(108,139)],blue,False)
    cv.setDash(3,2)
    for x,y,w,h in [(68,70,71,23),(60,99,39,25),(108,99,39,25),(61,128,27,23),(92,122,22,26),(118,128,27,23),(77,152,53,28)]:
        cv.roundRect(x,H-y-h,w,h,3,stroke=1,fill=0)
    cv.setDash()
    txt(104,214,'RGB   /   256 × 256',13,True)
    block(16,231,176,43,'SPIGA   /   98 points',blue)
    line([(104,218),(104,230)])
    line([(104,275),(104,291)])
    block(16,292,176,48,'One full face|Seven 64 × 64 regions',blue)
    line([(104,340),(104,357)])
    planes(22,371);txt(134,379,'MobileNetV2',13,True,blue);txt(134,397,'Shared frozen|backbone',12,color=muted)
    txt(104,438,'Same weights on all views',11,color=muted)
    line([(190,386),(211,386),(211,79),(230,79)],blue)
    line([(211,386),(211,457),(536,457),(536,131),(541,131)],blue)
    for j in range(1,7):line([(536,131+j*44),(541,131+j*44)],blue)
    block(231,52,125,55,'Pointwise|projection',plum)
    line([(356,79),(375,79)],plum)
    block(376,52,129,55,'160 channels|8 × 8 sites',plum)
    line([(441,107),(441,132)],plum)
    block(376,133,129,55,'Global mean|64 features',plum)
    line([(375,160),(357,160)],plum)
    block(231,133,125,55,'Task logit|and sign',plum)
    line([(293,188),(293,217)],plum)
    block(231,218,274,44,'Gradient-weighted activation map',plum)
    line([(505,79),(512,79),(512,240),(506,240)],plum)
    line([(368,262),(368,281)],plum)
    block(231,282,274,54,'Sample 16 × 16 sites per region|Rank activations within each box',plum)
    line([(368,336),(368,354)],plum)
    block(231,355,274,42,'Average the upper half',plum)
    txt(368,427,'Seven weights per portrait',13,True,plum)
    line([(505,376),(524,376),(524,60),(750,60),(750,83)],plum)
    for x,t in [(589,'Region'),(684,'Encoder'),(751,'Gate'),(820,'Features')]:
        txt(x,99,t,12,True,green)
    for j,name in enumerate(['Forehead','Eye L','Eye R','Cheek L','Nose','Cheek R','Mouth / chin']):
        y=116+j*44
        block(542,y,94,30,name,green,11.5)
        line([(636,y+15),(649,y+15)])
        block(650,y,66,30,'PEN '+str(j+1),green,11.5)
        line([(716,y+15),(731,y+15)])
        block(732,y,38,30,'w'+str(j+1),plum,12)
        line([(770,y+15),(782,y+15)])
        vector(785,y+6,70,18)
        line([(855,y+15),(869,y+15),(869,263),(881,263)],green,False,.8)
    block(881,223,48,80,'Join|112',green,12)
    txt(735,432,'Each PEN maps 1,280 pooled features to 16 values',12,color=green)
    line([(929,263),(946,263),(946,81),(969,81)],green)
    block(970,53,159,56,'Fusion MLP|112 to 64 to 2',rust)
    line([(1050,109),(1050,137)])
    block(970,138,159,49,'Select task logit',rust)
    line([(1050,187),(1050,206),(993,206),(993,223)],rust)
    line([(1050,206),(1107,206),(1107,311)],rust)
    block(964,224,128,56,'MT|Makeup',rust)
    block(1000,312,134,57,'CelebA|Heavy makeup',rust)
    txt(1050,407,'Two distinct labels',12,True,rust)
    txt(1050,425,'Separate thresholds',12,color=muted)
    panel(3,464,373,211,'A   Style assembly',plum,'#faf4fb')
    panel(388,464,373,211,'B   Selective whitening',blue,'#f0f6fb')
    panel(773,464,374,211,'C   Local supervision',green,'#edf8f4')
    block(15,519,146,46,'Channel mean|and scale',plum)
    line([(161,542),(206,542)])
    block(207,519,156,46,'Mix within task|and class',plum)
    line([(285,565),(285,588)])
    block(15,589,348,44,'Rescale standardized features and rectify',plum)
    txt(190,657,'Training only   /   one additional view',12,True,plum)
    for x,t in [(401,'Original'),(510,'Mixed')]:
        block(x,519,95,38,t,blue)
        line([(x+47,557),(x+47,576)])
        block(x,577,95,38,'Covariance',blue)
        line([(x+47,615),(x+47,624),(680,624),(680,609)],blue)
    block(621,533,119,75,'Mask large|changes and|penalize',blue)
    txt(574,657,'Class-dependent mask fractions',12,True,blue)
    planes(790,522)
    line([(842,546),(861,546)])
    block(862,520,127,49,'Independent|linear projection',green)
    line([(989,546),(1011,546)])
    vector(1013,537,108,18)
    line([(1067,557),(1067,578),(866,578),(866,593)])
    line([(1067,578),(1067,593)])
    block(787,594,160,38,'Metric loss',green)
    block(966,594,167,38,'Binary cross-entropy',green)
    txt(960,657,'Joint training of seven projections',12,True,green)
    txt(5,698,'PEN = patch embedding network       MLP = multilayer perceptron       L and R refer to image coordinates',13,color=muted,align='left')
    cv.save()
if __name__=='__main__':render()
