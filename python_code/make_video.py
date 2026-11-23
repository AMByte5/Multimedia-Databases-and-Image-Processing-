"""Retime an actual screen recording to 45 seconds; preserve audio if present.

Install imageio-ffmpeg, then run:
python python_code/make_video.py --input "path/to/recording.mp4"
"""
import argparse
import subprocess
from pathlib import Path
import cv2
import imageio_ffmpeg

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input',required=True,type=Path)
    parser.add_argument('--output',type=Path,default=Path(__file__).resolve().parents[1]/'45sec_video.mp4')
    args=parser.parse_args()
    if args.input.resolve()==args.output.resolve():
        raise ValueError('Use a different output path to preserve the source recording.')
    video=cv2.VideoCapture(str(args.input))
    fps=video.get(cv2.CAP_PROP_FPS);frames=video.get(cv2.CAP_PROP_FRAME_COUNT)
    video.release()
    if fps<=0 or frames<=0:
        raise ValueError('Cannot read the source video.')
    duration=frames/fps
    if not .5<=duration/45<=2:
        raise ValueError('Source duration must be between 22.5 and 90 seconds for this simple audio tempo adjustment.')
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-hide_banner','-y','-i',str(args.input),
        '-map','0:v:0','-map','0:a:0?','-vf',f'setpts=(PTS-STARTPTS)*45/{duration},fps=30',
        '-af',f'atempo={duration/45},apad,atrim=duration=45','-t','45','-frames:v','1350',
        '-c:v','libx264','-preset','medium','-crf','22','-c:a','aac','-b:a','160k',
        '-pix_fmt','yuv420p','-movflags','+faststart',str(args.output)],check=True)

if __name__=='__main__':
    main()
