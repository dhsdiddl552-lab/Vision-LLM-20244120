"""Jetson classroom demo. One frontal subject, head and waist visible. No safety certification."""
import os,sys,json,time,base64,subprocess,tempfile
from pathlib import Path
import cv2 as cv
import numpy as np

ROOT=Path.home()/'Vision-LLM-20244120'
SRC=ROOT/'src'
OUT=SRC/'output'/'outfit_demo'
CFG=OUT/'colors.json'
PIPE=('nvarguscamerasrc sensor-id=0 ! video/x-raw(memory:NVMM), width=1280, height=720, framerate=30/1 ! '
      'nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! '
      'queue leaky=downstream max-size-buffers=1 ! appsink drop=true max-buffers=1 sync=false')
LIMIT=[.22,.32]
def region(box,f):
    x,y,r,b=box
    return tuple(int(v) for v in [x+(r-x)*f[0],y+(b-y)*f[1],x+(r-x)*f[2],y+(b-y)*f[3]])
def ratio(hsv,rect,sample):
    x,y,r,b=rect
    part=hsv[y:b,x:r].astype(np.int16)
    if not part.size: return 0.
    h,s,v=sample
    d=np.abs(part[:,:,0]-h)
    mask=(np.minimum(d,180-d)<=10)&(np.abs(part[:,:,1]-s)<=85)&(np.abs(part[:,:,2]-v)<=70)&(part[:,:,1]>=35)
    return float(mask.mean())


from datetime import datetime
APP=[sys.executable,str(Path(__file__).resolve())]
MIC_DEVICE=os.getenv('MIC_DEVICE','plughw:1,0')
SPEAKER=os.getenv('PPE_SPEAKER','')
W=ROOT/'whisper.cpp'
WHISPER=W/'build-cpu/bin/whisper-cli'
BASE=W/'models/ggml-base.bin'
PIPER=ROOT/'.piper_venv/bin/python'
VOICE=SRC/'models/Piper/ko_KR-kss-medium.onnx'
GEMMA=SRC/'models/Gemma4/google_gemma-4-E2B-it-Q4_K_M.gguf'
PROJ=SRC/'models/Gemma4/mmproj-google_gemma-4-E2B-it-f16.gguf'
ENGINE=SRC/'models/YOLO/yolo11n_int8.engine'
MESSAGES={
    'CHECK HELMET':'작업자님, 안전모 착용이 확인되지 않습니다. 안전모를 확인해 주세요.',
    'CHECK VEST':'작업자님, 안전조끼 착용이 확인되지 않습니다. 안전조끼를 확인해 주세요.',
    'CHECK HELMET VEST':'작업자님, 안전모와 안전조끼를 모두 확인해 주세요.',
    'PASS':'모의 검사에서 안전모와 안전조끼 색상이 모두 확인됐습니다.'
}

def inspect(vals,samples):
    if None in samples:
        return 'CALIBRATE H + R'
    missing=[name for name,v,t in zip(['HELMET','VEST'],vals,LIMIT) if v<t]
    return 'CHECK '+' '.join(missing) if missing else 'PASS'

def text_to_speech(text):
    with tempfile.TemporaryDirectory() as tmp:
        wav=Path(tmp)/'response.wav'
        subprocess.run([PIPER,'-m','piper','-m',VOICE,'-f',wav,'--',text],check=True,timeout=60)
        subprocess.run(['aplay']+(['-D',SPEAKER] if SPEAKER else [])+[wav],check=True,timeout=90)

def speech_to_text():
    with tempfile.TemporaryDirectory() as tmp:
        wav=Path(tmp)/'input.wav'
        print('지금부터 5초간 질문하세요.',flush=True)
        subprocess.run(['arecord','-D',MIC_DEVICE,'-f','S16_LE','-r','16000','-c','1','-d','5',wav],
                       check=True,timeout=10)
        if wav.stat().st_size<=44:
            raise RuntimeError('녹음 데이터가 없습니다.')
        print('Whisper 음성 인식 중...',flush=True)
        result=subprocess.run([WHISPER,'-m',BASE,'-f',wav,'-l','ko','--no-timestamps'],
                              capture_output=True,text=True,check=True,timeout=60)
        return result.stdout.strip()

def describe(folder):
    q=(folder/'question.txt').read_text()
    from llama_cpp import Llama
    from llama_cpp.llama_chat_format import Gemma4ChatHandler
    
    handler=Gemma4ChatHandler(clip_model_path=str(PROJ))
    llm=Llama(model_path=str(GEMMA),chat_handler=handler,
              n_gpu_layers=-1,n_ctx=2048,n_batch=32,n_ubatch=32,verbose=False)
    data=base64.b64encode((folder/'scene.jpg').read_bytes()).decode()
    state=(folder/'status.json').read_text()
    prompt=('교육용 복장 시연이다. 사진과 색상 측정 결과를 참고해 질문에 한국어 두 문장 이내로 답해. '
            '갈색 모자를 안전모로, 빨간 니트를 안전조끼로 간주하는 모의 작업장이다. 답변에는 안전모와 안전조끼라는 이름만 사용해. CHECK는 해당 항목 재확인, PASS는 두 색상 일치다. 사진과 결과가 다르면 재검사를 안내해. 안전이나 인증 여부를 단정하지 마. '
            +state+' 질문 '+q)
    result=llm.create_chat_completion(messages=[{'role':'user','content':[
        {'type':'text','text':prompt},{'type':'image_url','image_url':{'url':'data:image/jpeg;base64,'+data}}]}],
        max_tokens=100,temperature=.2)
    msg=result['choices'][0]['message']['content'] or '확인이 어렵습니다.'
    (folder/'reply.txt').write_text(msg.strip())

def live(folder):
    from ultralytics import YOLO
    model=YOLO(str(ENGINE),task='detect')
    samples=json.loads(CFG.read_text()) if CFG.exists() else [None,None]
    cam=cv.VideoCapture(PIPE,cv.CAP_GSTREAMER)
    if not cam.isOpened(): raise RuntimeError('CSI 카메라를 열 수 없습니다. 다른 카메라 셀을 종료하세요.')
    prev=None
    since=0
    proc=None
    warned=False
    logged=False
    last_warning=-100
    try:
        while True:
            ok,frame=cam.read()
            if not ok: raise RuntimeError('카메라 읽기 실패')
            boxes=model.predict(frame,classes=[0],conf=.45,verbose=False)[0].boxes.xyxy.cpu().numpy()
            view=frame.copy()
            rects=[]
            vals=[]
            state='STANDBY' if len(boxes)==0 else 'ONE PERSON ONLY'
            if len(boxes)==1:
                box=boxes[0].astype(int)
                x,y,r,b=box
                cv.rectangle(view,(x,y),(r,b),(255,190,40),2)
                if b-y<220 or y<6:
                    state='SHOW HEAD AND WAIST'
                else:
                    rects=[region(box,(.26,0,.74,.145)),region(box,(.25,.32,.75,.65))]
                    hsv=cv.cvtColor(cv.GaussianBlur(frame,(5,5),0),cv.COLOR_BGR2HSV)
                    for i,rect in enumerate(rects):
                        val=ratio(hsv,rect,samples[i]) if samples[i] else 0
                        vals.append(val)
                        col=(50,230,50) if val>=LIMIT[i] else (0,165,255)
                        cv.rectangle(view,rect[:2],rect[2:],col,2)
                        cv.putText(view,('HELMET ' if i==0 else 'VEST ')+f'{val:.0%}',(rect[0],rect[1]+20),0,.6,col,2)
                    state=inspect(vals,samples)
            now=time.monotonic()
            if prev!=state:
                prev=state
                since=now
                warned=False
                logged=False
            stable=now-since>=2 and (state=='PASS' or state.startswith('CHECK'))
            if stable and not logged:
                event=dict(time=datetime.now().isoformat(timespec='seconds'),simulation=True,state=state,
                           helmet_color_ratio=round(vals[0],3),vest_color_ratio=round(vals[1],3))
                with (OUT/'events.jsonl').open('a') as log:
                    print(json.dumps(event),file=log)
                logged=True
            if stable and now-last_warning>10 and state.startswith('CHECK') and not warned and (proc is None or proc.poll() is not None):
                warned=True
                last_warning=now
                msg=MESSAGES[state]
                print(msg,flush=True)
                proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'say',msg])
            color=(30,230,30) if stable and state=='PASS' else ((0,30,255) if stable else (0,210,255))
            view=cv.copyMakeBorder(view,56,45,0,0,cv.BORDER_CONSTANT,value=(30,24,18))
            cv.putText(view,'PPE CHECK   /   STATION 01    |    SIMULATION',(16,35),0,.68,(225,225,225),2)
            display=state.replace('HELMET VEST','HELMET + VEST')
            if not stable and (state=='PASS' or state.startswith('CHECK')):
                display='INSPECTING'
            cv.putText(view,display,(660,36),0,.84,color,2)
            cv.putText(view,'H helmet sample | R vest sample | G image | V voice | Q exit',(12,view.shape[0]-15),0,.65,(255,255,255),2)
            cv.imshow('PPE Inspection - Demo',view)
            k=cv.waitKey(1)&255
            if 65<=k<=90: k+=32
            if k==ord('q'): break
            if k in (ord('h'),ord('r')):
                i=int(k==ord('r'))
                a,d,w,h=cv.selectROI('Sample',frame,False,False)
                cv.destroyWindow('Sample')
                if w*h:
                    bh=cv.cvtColor(frame[d:d+h,a:a+w],cv.COLOR_BGR2HSV).reshape(-1,3)
                    hue=int(np.bincount(bh[:,0],minlength=180).argmax())
                    samples[i]=[hue,int(np.median(bh[:,1])),int(np.median(bh[:,2]))]
                    if samples[i][1]<35:
                        print('채도가 너무 낮아요. 더 밝고 선명한 영역을 선택하세요.')
                        samples[i]=None
                    CFG.write_text(json.dumps(samples))
                    print('색상 저장',samples,flush=True)
                    prev=None
            if k in (ord('g'),ord('v')):
                if not stable:
                    print('한 명이 화면에 들어와 결과가 2초 유지되면 다시 누르세요.')
                    continue
                if not cv.imwrite(str(folder/'scene.jpg'),cv.resize(frame,(640,360))): raise IOError('사진 저장 실패')
                (folder/'status.json').write_text(json.dumps(dict(simulation=True,state=state,helmet_color_ratio=vals[0],vest_color_ratio=vals[1])))
                (folder/'mode').write_text('voice' if k==ord('v') else 'image')
                return 'voice' if k==ord('v') else 'image'
    finally:
        cam.release()
        cv.destroyAllWindows()
        if proc: proc.wait()


def check():
    import shutil
    for f in (ENGINE,WHISPER,BASE,PIPER,VOICE,Path(str(VOICE)+'.json'),GEMMA,PROJ,Path('/dev/video0')):
        print('OK  ' if f.exists() else '확인 필요 ',f)
    for cmd in ('arecord','aplay'):
        print(cmd,shutil.which(cmd))
    print('녹음',MIC_DEVICE,'재생',SPEAKER or '기본 장치')
    print('GStreamer', [l.strip() for l in cv.getBuildInformation().splitlines() if 'GStreamer' in l])
    from ultralytics import YOLO
    from llama_cpp.llama_chat_format import Gemma4ChatHandler
    print('라이브러리 로드 성공')

def run_demo():
    # Use separate processes so TensorRT and Gemma do not hold GPU memory together.
    while True:
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)
            print('카메라 시작 | H 안전모 R 안전조끼 G 이미지 설명 V 음성 질문 Q 종료',flush=True)
            subprocess.run(APP+['camera',tmp],check=True)
            if not (folder/'mode').exists(): return
            voice=(folder/'mode').read_text()=='voice'
            state=json.loads((folder/'status.json').read_text())['state']
            q='안전모와 안전조끼 점검 결과를 알려 주세요.'
            if voice:
                try:
                    q=speech_to_text()
                    if not q: raise RuntimeError('인식된 질문이 없습니다.')
                except (OSError,RuntimeError,subprocess.SubprocessError) as err:
                    print('녹음 또는 인식 실패',err,'G 키로도 이미지 분석이 가능합니다.')
                    continue
            print('질문',q,'\nGemma 이미지 분석 중...',flush=True)
            (folder/'question.txt').write_text(q)
            try:
                subprocess.run(APP+['describe',tmp],check=True,timeout=180)
                msg=(folder/'reply.txt').read_text().strip() or '확인이 어렵습니다.'
            except (OSError,subprocess.SubprocessError) as err:
                print('Gemma 실행 실패',err)
                msg='색상 검사 결과만 안내합니다. '+MESSAGES[state]
            print('답변',msg,flush=True)
            try: text_to_speech(msg)
            except (OSError,subprocess.SubprocessError) as err: print('재생 실패',err)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True,parents=True)
    cmd=sys.argv[1] if len(sys.argv)>1 else 'run'
    if cmd=='say': text_to_speech(sys.argv[2])
    elif cmd=='camera': live(Path(sys.argv[2]))
    elif cmd=='describe': describe(Path(sys.argv[2]))
    elif cmd=='--check': check()
    elif cmd=='--audio':
        q=speech_to_text()
        print('인식 결과',q)
        text_to_speech(q or '음성을 인식하지 못했습니다.')
    else:
        try: run_demo()
        except KeyboardInterrupt: print('종료')

