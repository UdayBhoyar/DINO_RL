# --- Imports ---
import math
import random
from dataclasses import dataclass
from typing import Optional, List
import numpy as np

try:
    import pygame
except Exception:
    pygame = None

# --- Constants ---
SCREEN_W = 880
SCREEN_H = 260
GROUND_Y = 220

DINO_W = 44
DINO_H = 48
DINO_DUCK_W = 59
DINO_DUCK_H = 34

GRAVITY = 0.9
JUMP_V = -14.0

BASE_SPEED = 7.0
MAX_SPEED = 18.0
SPEED_INCREASE_PER_STEP = 0.002
SPEED_BONUS_PER_SCORE = 0.002

SPAWN_COOLDOWN_MIN = 60
SPAWN_COOLDOWN_MAX = 120

BIRD_MIN_SCORE = 200
BIRD_HEIGHTS = [110, 145, 180]

CYCLE_STEPS = 1800

# --- Obstacle dataclass ---
@dataclass
class Obstacle:
    kind: str
    x: float
    y: float
    w: float
    h: float
    vx: float
    data: dict
    passed: bool = False
    def rect(self): return (self.x, self.y, self.w, self.h)

# --- Dino class ---
class Dino:
    def __init__(self):
        self.reset()
    def reset(self):
        self.x = 70
        self.y = GROUND_Y - DINO_H
        self.vy = 0.0
        self.ducking = False
        self.on_ground = True
        self.anim_t = 0
    def bbox(self):
        if self.ducking and self.on_ground:
            return (self.x, self.y + (DINO_H - DINO_DUCK_H), DINO_DUCK_W, DINO_DUCK_H)
        else:
            return (self.x, self.y, DINO_W, DINO_H)
    def step_physics(self, action: int):
        if action == 1 and self.on_ground:
            self.vy = JUMP_V
            self.on_ground = False
            self.ducking = False
        elif action == 2 and self.on_ground:
            self.ducking = False
        else:
            if self.on_ground:
                self.ducking = False
        self.vy += GRAVITY
        self.y += self.vy
        ground_y = GROUND_Y - (DINO_DUCK_H if (self.ducking and self.on_ground) else DINO_H)
        if self.y > ground_y:
            self.y = ground_y
            self.vy = 0.0
            self.on_ground = True
        else:
            self.on_ground = False
        self.anim_t += 1

# --- Environment ---
class DinoEnv:
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 60}
    def __init__(self, render_mode: Optional[str]=None, seed: Optional[int]=None):
        self.render_mode = render_mode
        self.screen_width = SCREEN_W
        self.screen_height = SCREEN_H
        self.speed = BASE_SPEED
        self.score = 0
        self.high_score = 0
        self.frames = 0
        self.np_random = np.random.RandomState()
        self.seed(seed)
        self.dino = Dino()
        self.obstacles: List[Obstacle] = []
        self.spawn_cooldown = 60
        self.clouds = self._init_clouds()
        self.ground_offset = 0.0
        self.steps = 0
        self.episode_reward = 0.0
        self.max_steps = 5000
        self.screen = None
        self.clock = None
        self._last_frame = None

    def close(self):
        if pygame is not None:
            try:
                pygame.quit()
            except Exception:
                pass
        self.screen = None
        self.clock = None

    # --- Seed ---
    def seed(self, seed: Optional[int]=None):
        if seed is not None:
            self.np_random.seed(seed)
            random.seed(seed)

    # --- Reset ---
    def reset(self, seed: Optional[int]=None):
        self.seed(seed)
        self.speed = BASE_SPEED
        self.score = 0
        self.frames = 0
        self.dino.reset()
        self.obstacles = []
        self.spawn_cooldown = 90
        self.clouds = self._init_clouds()
        self.ground_offset = 0.0
        self.steps = 0
        self.episode_reward = 0.0
        obs = self._get_obs()
        if self.render_mode == "human":
            self._init_pygame()
        return obs, {}

    # --- Step ---
    def step(self, action: int):
        self.steps += 1
        self.frames += 1
        reward = 0.12
        self.speed = min(MAX_SPEED, self.speed + SPEED_INCREASE_PER_STEP + (SPEED_BONUS_PER_SCORE*(self.score//100)))
        self.dino.step_physics(action)
        self.ground_offset = (self.ground_offset + self.speed) % self.screen_width
        self._update_clouds()
        for ob in self.obstacles: ob.x -= self.speed
        self.obstacles = [ob for ob in self.obstacles if (ob.x + ob.w) > 0]
        if self.spawn_cooldown > 0: self.spawn_cooldown -= 1
        else:
            last_x = max((ob.x+ob.w for ob in self.obstacles), default=0)
            if last_x < (self.screen_width - 220 - 8*self.speed):
                self._spawn_obstacle()
                self.spawn_cooldown = self.np_random.randint(SPAWN_COOLDOWN_MIN, SPAWN_COOLDOWN_MAX)
        terminated = False
        for ob in self.obstacles:
            if not ob.passed and (ob.x + ob.w) < self.dino.x:
                ob.passed = True
                reward += 1.0
            if self._collides(self.dino.bbox(), ob.rect()):
                reward -= 10.0
                terminated = True
                break
        truncated = (self.steps >= self.max_steps)
        self.score += self.speed*0.1
        self.high_score = max(self.high_score, int(self.score))
        self.episode_reward += reward
        if self.render_mode is not None: self._render_frame()
        return self._get_obs(), reward, terminated, truncated, {}

    # --- Observation ---
    def _get_obs(self):
        next_ob = self._get_next_obstacle()
        if next_ob is None:
            dist, ow, oh, oy = 1.0, 0.0, 0.0, 0.0
        else:
            # Ignore birds flying above the Dino
            if next_ob.kind == "bird" and (next_ob.y + next_ob.h) < self.dino.y:
                dist, ow, oh, oy = 1.0, 0.0, 0.0, 0.0
            else:
                raw_dist = next_ob.x - self.dino.x
            # only trigger jump when obstacle is closer than 120 pixels
                react_dist = max(raw_dist, 120)
                dist = float(np.clip(react_dist / self.screen_width, 0.0, 1.0))
                ow = float(np.clip(next_ob.w/80.0, 0.0, 1.0))
                oh = float(np.clip(next_ob.h/90.0, 0.0, 1.0))
                oy = float(np.clip((GROUND_Y - next_ob.y)/SCREEN_H, 0.0, 1.0))
        dino_y_norm = np.clip((GROUND_Y - self.dino.y)/GROUND_Y, 0.0, 1.0)
        dino_vy_norm = np.clip(self.dino.vy/18.0, -1.0, 1.0)
        speed_norm = np.clip((self.speed - BASE_SPEED)/(MAX_SPEED - BASE_SPEED), 0.0, 1.0)
        return np.array([dist, ow, oh, oy, dino_y_norm, dino_vy_norm, speed_norm], dtype=np.float32)

    # --- Helpers ---
    def _get_next_obstacle(self):
        # Skip birds above the Dino
        candidates = [ob for ob in self.obstacles if (ob.x+ob.w)>=self.dino.x and not (ob.kind=="bird" and (ob.y+ob.h)<self.dino.y)]
        return min(candidates,key=lambda o:o.x) if candidates else None
    @staticmethod
    def _collides(a,b):
        ax,ay,aw,ah = a
        bx,by,bw,bh = b
        return (ax<bx+bw and ax+aw>bx and ay<by+bh and ay+ah>by)
    def _spawn_obstacle(self):
        allow_bird = (self.score>=BIRD_MIN_SCORE)
        choices = ["cactus_s","cactus_l","cactus_m","cactus_twin"]
        weights=[0.35,0.2,0.25,0.2]
        if allow_bird: choices.append("bird"); weights.append(0.22)
        kind = random.choices(choices,weights=weights,k=1)[0]
        if kind.startswith("cactus"):
            if kind=="cactus_s": w,h=18,36
            elif kind=="cactus_l": w,h=28,48
            elif kind=="cactus_m": w,h=24,42
            else: w,h=44,42
            x = self.screen_width+20
            y = GROUND_Y-h
            vx=-self.speed
            self.obstacles.append(Obstacle(kind,float(x),float(y),float(w),float(h),vx,{}))
        else:
            lane=random.choice(BIRD_HEIGHTS)
            w,h=46,40
            x=self.screen_width+30
            y=lane-h//2
            vx=-self.speed*1.05
            self.obstacles.append(Obstacle("bird",float(x),float(y),float(w),float(h),vx,{"flap":0}))

    # --- Clouds ---
    def _init_clouds(self):
        clouds=[]
        for _ in range(4):
            clouds.append([float(self.np_random.randint(0,self.screen_width)), float(self.np_random.randint(30,120))])
        return clouds
    def _update_clouds(self):
        for c in self.clouds: c[0]-=self.speed*0.3
        for c in self.clouds:
            if c[0]<-40: c[0]=self.screen_width+self.np_random.randint(0,120); c[1]=self.np_random.randint(30,120)
    def _day_night_colors(self):
        phase=(self.frames%CYCLE_STEPS)/CYCLE_STEPS
        t=0.5*(1-math.cos(2*math.pi*phase))
        def lerp(a,b,s): return int(a+(b-a)*s)
        bg=(lerp(247,32,t),lerp(247,32,t),lerp(247,32,t))
        ink=(lerp(30,230,t),lerp(30,230,t),lerp(30,230,t))
        return bg,ink

    # --- Render ---
    def _init_pygame(self):
        if pygame is None: raise RuntimeError("pygame not installed")
        if self.screen is None:
            pygame.init()
            flags=0 if self.render_mode=="human" else pygame.HIDDEN
            self.screen=pygame.display.set_mode((self.screen_width,self.screen_height),flags)
            pygame.display.set_caption("Dino-RL")
            self.clock=pygame.time.Clock()
    def _draw_cloud(self,surf,x,y,ink):
        pygame.draw.circle(surf,ink,(int(x),int(y)),10,1)
        pygame.draw.circle(surf,ink,(int(x)+12,int(y)+3),8,1)
        pygame.draw.circle(surf,ink,(int(x)-12,int(y)+3),8,1)
    def _draw_ground(self,surf,ink):
        y=GROUND_Y
        for i in range(-self.screen_width,self.screen_width*2,16):
            x=(i-int(self.ground_offset))%(self.screen_width*2)-self.screen_width
            pygame.draw.line(surf,ink,(x,y),(x+8,y),2)
    def _draw_dino(self,surf,ink):
        x,y,w,h=self.dino.bbox()
        pygame.draw.rect(surf,ink,(x,y,w,h),0)
        if not self.dino.ducking or not self.dino.on_ground:
            pygame.draw.rect(surf,(255,0,0),(int(x+w-8),int(y+8),3,3),0)
    def _draw_obstacle(self,surf,ob,ink):
        if ob.kind=="bird":
            pygame.draw.rect(surf,ink,(int(ob.x),int(ob.y),int(ob.w),int(ob.h)),2)
            flap=(self.frames//8)%2
            if flap==0:
                pygame.draw.line(surf,ink,(int(ob.x)+6,int(ob.y)+int(ob.h/2)),(int(ob.x)+20,int(ob.y)+int(ob.h/2)-10),2)
                pygame.draw.line(surf,ink,(int(ob.x)+int(ob.w)-6,int(ob.y)+int(ob.h/2)),(int(ob.x)+int(ob.w)-20,int(ob.y)+int(ob.h/2)-10),2)
            else:
                pygame.draw.line(surf,ink,(int(ob.x)+6,int(ob.y)+int(ob.h/2)),(int(ob.x)+20,int(ob.y)+int(ob.h/2)+10),2)
                pygame.draw.line(surf,ink,(int(ob.x)+int(ob.w)-6,int(ob.y)+int(ob.h/2)),(int(ob.x)+int(ob.w)-20,int(ob.y)+int(ob.h/2)+10),2)
        else:
            pygame.draw.rect(surf,ink,(int(ob.x),int(ob.y),int(ob.w),int(ob.h)),0)
            pygame.draw.rect(surf,ink,(int(ob.x)-4,int(ob.y)+8,6,8),0)
            pygame.draw.rect(surf,ink,(int(ob.x)+int(ob.w)-2,int(ob.y)+12,6,8),0)
    def _render_frame(self):
        if pygame is None: return
        if self.screen is None: self._init_pygame()
        for event in pygame.event.get():
            if event.type==pygame.QUIT: pygame.quit()
        bg,ink=self._day_night_colors()
        self.screen.fill(bg)
        for cx,cy in self.clouds: self._draw_cloud(self.screen,cx,cy,ink)
        self._draw_ground(self.screen,ink)
        for ob in self.obstacles: self._draw_obstacle(self.screen,ob,ink)
        self._draw_dino(self.screen,ink)
        font=pygame.font.SysFont(None,22)
        s=f"{int(self.score):05d}"
        hs=f"HI {self.high_score:05d}"
        hud=font.render(f"{hs}   {s}",True,ink)
        self.screen.blit(hud,(self.screen_width-220,10))
        pygame.display.flip()
        self.clock.tick(self.metadata["render_fps"])
        self._last_frame=None
        if self.render_mode=="rgb_array":
            import pygame.surfarray as surfarray
            arr=surfarray.array3d(self.screen)
            self._last_frame=np.transpose(arr,(1,0,2)).copy()
