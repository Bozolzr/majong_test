from agent import MahjongGBAgent
from collections import defaultdict
import numpy as np

try:
    from MahjongGB import MahjongFanCalculator
except:
    print('MahjongGB library required! Please visit https://github.com/ailab-pku/PyMahjongGB for more information.')
    raise

class FeatureAgent(MahjongGBAgent):
    '''
    扩展特征后：
    observation: 112*4*9（原6 + 吃碰杠18 + 弃牌历史84 + 剩余牌4）
    action_mask: 235（保持不变）
    '''
    # 总通道数：6+18+84+4=112
    OBS_SIZE = 112
    ACT_SIZE = 235
    
    # 特征通道索引定义（核心：明确各部分的起始和结束索引）
    OFFSET_OBS = {
        # 原有特征（0-5）
        'SEAT_WIND' : 0,          # 0：座位风
        'PREVALENT_WIND' : 1,     # 1：圈风
        'HAND' : 2,               # 2-5：手牌计数（4通道）
        # 其他玩家吃碰杠（6-23：3玩家×6通道=18）
        'OTHER_CHI_PENG_GANG': 6, # 起始索引：玩家1(6-11)、玩家2(12-17)、玩家3(18-23)
                                  # 每个玩家内：4吃(0-3)、1碰(4)、1杠(5)
        # 其他玩家弃牌历史（24-107：3玩家×28通道=84）
        'OTHER_DISCARD_HIST': 24, # 起始索引：玩家1(24-51)、玩家2(52-79)、玩家3(80-107)
        # 剩余牌（108-111：4通道）
        'REMAIN_TILES': 108       # 0：剩余数量、1：归一化、2：稀缺标记、3：花色统计
    }

    OFFSET_ACT = {
        'Pass' : 0,
        'Hu' : 1,
        'Play' : 2,
        'Chi' : 36,
        'Peng' : 99,
        'Gang' : 133,
        'AnGang' : 167,
        'BuGang' : 201
    }

    TILE_LIST = [
        *('W%d'%(i+1) for i in range(9)),
        *('T%d'%(i+1) for i in range(9)),
        *('B%d'%(i+1) for i in range(9)),
        *('F%d'%(i+1) for i in range(4)),
        *('J%d'%(i+1) for i in range(3))
    ]
    OFFSET_TILE = {c : i for i, c in enumerate(TILE_LIST)}

    def __init__(self, seatWind):
        self.seatWind = seatWind
        self.packs = [[] for i in range(4)]
        self.history = [[] for i in range(4)]  # 存储每个玩家的弃牌历史（时序）
        self.tileWall = [21] * 4
        self.shownTiles = defaultdict(int)
        self.wallLast = False
        self.isAboutKong = False

        # 初始化112通道×36牌型的观测数组
        self.obs = np.zeros((self.OBS_SIZE, 36))
        # 初始化座位风
        self.obs[self.OFFSET_OBS['SEAT_WIND']][self.OFFSET_TILE['F%d' % (self.seatWind + 1)]] = 1

        # 新增：记录每个玩家的吃牌详细信息（用于编码4个吃通道）
        self.chi_details = [defaultdict(list) for _ in range(4)]  # 每个玩家的吃牌类型+牌型