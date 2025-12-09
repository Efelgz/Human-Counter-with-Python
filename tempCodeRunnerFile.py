import numpy as np
import cv2 as cv
import time

class Person:
    def __init__(self, id, x, y, max_age):
        self.id = id
        self.x = x
        self.y = y
        self.age = 0
        self.max_age = max_age
        self.going_up_status = False
        self.going_down_status = False
        self.past_y = [] 
        self.crossed_up = False
        self.crossed_down = False

    def getX(self):
        return self.x

    def getY(self):
        return self.y

    def getId(self):
        return self.id

    def updateCoords(self, cx, cy):

        self.past_y.append(self.y)
        if len(self.past_y) > 5: 
            self.past_y.pop(0)

        self.x = cx
        self.y = cy
        self.age = 0  

    def age_one(self):
        self.age += 1

    def check_up_crossing(self, line_up, line_down):
        if self.crossed_up:
            return False
        if len(self.past_y) > 5:
            if self.past_y[-2]>line_down and self.y< line_up:
                self.crossed_up = True
                return True
        return False
    
    def check_down_crossing(self, line_up, line_down):
        if self.crossed_down:
            return False
        if len(self.past_y) >= 2:
            if self.past_y[-2]<line_up and self.y> line_down:
                self.crossed_down = True
                return True
        return False
    
    def going_UP(self, line_down, line_up):
        if len(self.past_y) >= 2 and self.past_y[-2] >= line_down and self.y <= line_up and not self.going_up_status:
            self.going_up_status = True
            return True
        return False

    def going_DOWN(self, line_down, line_up):
        if len(self.past_y) >= 2 and self.past_y[-2] <= line_up and self.y >= line_down and not self.going_down_status:
            self.going_down_status = True
            return True
        return False

try:
    log=open("human_counter_log.txt", "w")
except:
    print("Log file could not be created")

countup=0
countdown=0

cap=cv.VideoCapture("Background_Video.mp4")

fps=cap.get(cv.CAP_PROP_FPS)
print("FPS:", fps)
h=480
w=640

frameare=h * w
areaTh=int(frameare*0.005)
print("Area Threshold:", areaTh)

line_up=int(2*(h/5))
line_down=int(3*(h/5))

up_limit=int(1*(h/5))
down_limit=int(4*(h/5))

line_down_color=(255,0,0)
line_up_color=(0,0,255)

print("Red line y:", str(line_down))
print("Blue line y:", str(line_up))
line_down_color=(255,0,0)
line_up_color=(0,0,255)

pt1=[0, line_down]
pt2=[w, line_down]
pts_L1=np.array([pt1,pt2], np.int32)
pts_L1=np.array([pt1,pt2], np.int32)
pts_L1=pts_L1.reshape((-1,1,2))
pt3=[0, line_up]
pt4=[w, line_up]
pts_L2=np.array([pt3,pt4], np.int32).reshape((-1,1,2))

pt5=[0, up_limit]
pt6=[w, up_limit]
pts_L3=np.array([pt5,pt6], np.int32)
pts_L3=pts_L3.reshape((-1,1,2))
pt7=[0, down_limit]
pt8=[w, down_limit]
pts_L4=np.array([pt7,pt8], np.int32)
pts_L4=pts_L4.reshape((-1,1,2))

fgbg = cv.createBackgroundSubtractorMOG2(
    history=500,          
    varThreshold=25,      
    detectShadows=False  
)

kernelOp=np.ones((5,5),np.uint8)
kernelCl=np.ones((11,11),np.uint8)

#variables
font=cv.FONT_HERSHEY_SIMPLEX
persons=[]
max_p_age=20
pid=1
if not cap.isOpened():
    print("Error opening video stream or file")
    exit()
while(cap.isOpened()):
    ret, frame=cap.read()
    
    if not ret:
        print("EOF")
        print("UP:", countup)
        print("DOWN:", countdown)
        break
    
    i=0
    while i<len(persons):
        if persons[i].age > max_p_age:
            persons.pop(i)
        else:
            persons[i].age_one()
            i+=1

    
    fgmask=fgbg.apply(frame)
    
    ret_imBin, imBin=cv.threshold(fgmask,50,255,cv.THRESH_BINARY)
    # ret_imBin2, imBin2=cv.threshold(fgmask2,50,255,cv.THRESH_BINARY)
    
    mask=cv.morphologyEx(imBin, cv.MORPH_OPEN, kernelOp)
    mask=cv.morphologyEx(mask, cv.MORPH_CLOSE, kernelCl)
    # mask2=cv.morphologyEx(imBin2, cv.MORPH_OPEN, kernelOp)
    # mask2=cv.morphologyEx(mask2, cv.MORPH_CLOSE, kernelCl)
    contours0, hierarchy=cv.findContours(mask, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    for cnt in contours0:
        area=cv.contourArea(cnt)
        if area>areaTh:
            M=cv.moments(cnt)
            if M['m00']==0:
                continue
            
            cx=int(M['m10']/M['m00'])
            cy=int(M['m01']/M['m00'])
            new=True
            if cy in range(up_limit, down_limit):
                for i in persons:
                    if abs(cx - i.getX()) <30 and abs(cy - i.getY()) <= 50:
                        new=False
                        i.updateCoords(cx,cy)
                        if i.check_up_crossing(line_up, line_down):
                            countup+=1
                        elif i.check_down_crossing(line_up, line_down):
                            countdown+=1
                            print("ID:",i.getId(),"crossed going up at",time.strftime("%c"))
                            log.write("ID: "+str(i.getId())+" crossed going up at "+time.strftime("%c")+"\n")
                        elif i.check_down_crossing(line_down, line_up):
                            countdown+=1
                            print("ID:",i.getId(),"crossed going down at",time.strftime("%c"))
                            log.write("ID: "+str(i.getId())+" crossed going down at "+time.strftime("%c")+"\n")
                        break
                if new==True:
                    p=Person(pid,cx,cy,max_p_age)
                    persons.append(p)
                    pid+=1
            cv.circle(frame,(cx,cy),5,(0,0,255),-1)
            img=cv.rectangle(frame,(cx-int(w/20),cy-int(h/20)),(cx+int(w/20),cy+int(h/20)),(0,255,0),2)

#Drawing lines for counting
    cv.polylines(frame,[pts_L1],False,line_down_color,thickness=2)
    cv.polylines(frame,[pts_L2],False,line_up_color,thickness=2)

    cv.polylines(frame,[pts_L3],False,(255,255,255),thickness=1)
    cv.polylines(frame,[pts_L4],False,(255,255,255),thickness=1)
    cv.putText(frame, "UP: "+str(countup), (10,40), font, 0.5, (255,255,255), 2, cv.LINE_AA)
    cv.putText(frame, "DOWN: "+str(countdown), (10,60), font, 0.5, (255,255,255), 2, cv.LINE_AA)

    cv.imshow('Frame',frame)
    cv.imshow('Mask',mask)
    k = cv.waitKey(30) & 0xff
    if k == 27:
        break    
cv.destroyAllWindows()
log.close()
cap.release()
