from GF_factors import *
import pandas as pd
import numpy as np

# 设置Pandas显示选项
pd.set_option('expand_frame_repr', False)
pd.set_option('display.max_rows', 5000)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)
pd.set_option('display.float_format', lambda x: '%.4f' % x)


def GF_stock(df_old):
    # 基础数据准备
    df = df_old[['date', 'open', 'high', 'low', 'close', 'volume', 'turn', 'amount', 'pctChg']].copy()
    df['volume'] = df['volume'].astype(float)
    df.loc[:, 'volume'] = df['volume'] / 100  # 统一单位
    CLOSE = df['close'].values
    OPEN = df['open'].values
    HIGH = df['high'].values
    LOW = df['low'].values
    VOL = df['volume'].values
    AMOUNT = df['amount'].values


    # 初始化结果容器    # 初始化结果容器
    dfs = [df]

    # ------------------ 表34:价格动量指标 ------------------------------
    # DPO
    dfs.append(pd.DataFrame({'DPO': DPO(CLOSE)}))

    # ER
    BullPower, BearPower = ER(CLOSE, HIGH, LOW)
    dfs.append(pd.DataFrame({'BullPower': BullPower, 'BearPower': BearPower}))
    # TII
    dfs.append(pd.DataFrame({'TII': TII(CLOSE)}))
    # PO
    dfs.append(pd.DataFrame({'PO': PO(CLOSE)}))
    # MADisplaced
    dfs.append(pd.DataFrame({'MADisplaced': MADisplaced(CLOSE)}))
    # T3
    dfs.append(pd.DataFrame({'T3': T3(CLOSE)}))
    # POS
    dfs.append(pd.DataFrame({'POS': POS(CLOSE)}))
    # PAC
    UPPER, LOWER = PAC(HIGH, LOW)
    dfs.append(pd.DataFrame({'PAC_UPPER': UPPER, 'PAC_LOWER': LOWER}))
    # ADTM
    dfs.append(pd.DataFrame({'ADTM': ADTM(OPEN, HIGH, LOW)}))
    # ZLMACD
    dfs.append(pd.DataFrame({'ZLMACD': ZLMACD(CLOSE)}))
    # TMA
    dfs.append(pd.DataFrame({'TMA': TMA(CLOSE)}))
    # TYP
    TYPMA1, TYPMA2 = TYP(CLOSE, HIGH, LOW)
    dfs.append(pd.DataFrame({'TYPMA1': TYPMA1, 'TYPMA2': TYPMA2}))
    # KDJD
    K, D = KDJD(CLOSE, HIGH, LOW)
    dfs.append(pd.DataFrame({'KDJD_K': K, 'KDJD_D': D}))
    # VMA
    dfs.append(pd.DataFrame({'VMA': VMA(CLOSE, OPEN, HIGH, LOW)}))
    # BIAS
    dfs.append(pd.DataFrame({'BIAS': BIAS(CLOSE)}))
    # WMA
    dfs.append(pd.DataFrame({'WMA': WMA(CLOSE)}))
    # DDI
    dfs.append(pd.DataFrame({'DDI': DDI(CLOSE, HIGH, LOW)}))
    # HMA
    dfs.append(pd.DataFrame({'HMA': HMA(HIGH)}))
    # SROC
    dfs.append(pd.DataFrame({'SROC': SROC(CLOSE)}))
    # EXPMA
    dfs.append(pd.DataFrame({'EXPMA': EXPMA(CLOSE)}))
    # DC
    DC_UPPER, DC_LOWER, DC_MIDDLE = DC(HIGH, LOW)
    dfs.append(pd.DataFrame({'DC_UPPER': DC_UPPER, 'DC_LOWER': DC_LOWER, 'DC_MIDDLE': DC_MIDDLE}))
    # VIDYA
    dfs.append(pd.DataFrame({'VIDYA': VIDYA(CLOSE)}))
    # Qstick
    dfs.append(pd.DataFrame({'Qstick': Qstick(CLOSE, OPEN)}))
    # FB
    FB_UPPER, FB_LOWER = FB(CLOSE, HIGH, LOW)
    dfs.append(pd.DataFrame({'FB_UPPER': FB_UPPER, 'FB_LOWER': FB_LOWER}))
    # DEMA
    dfs.append(pd.DataFrame({'DEMA': DEMA(CLOSE)}))
    # APZ
    APZ_UPPER, APZ_LOWER = APZ(CLOSE, HIGH, LOW)
    dfs.append(pd.DataFrame({'APZ_UPPER': APZ_UPPER, 'APZ_LOWER': APZ_LOWER}))
    # ASI
    ASI_val, ASIT_val = ASI(CLOSE, HIGH, LOW, OPEN)
    dfs.append(pd.DataFrame({'ASI': ASI_val, 'ASIT': ASIT_val}))
    # Arron
    ArronUp, ArronDown, ArronOs = Arron(CLOSE, HIGH, LOW)
    dfs.append(pd.DataFrame({'ArronUp': ArronUp, 'ArronDown': ArronDown, 'ArronOs': ArronOs}))
    # KC
    KC_Upper, KC_Lower = KC(CLOSE, HIGH, LOW)
    dfs.append(pd.DataFrame({'KC_Upper': KC_Upper, 'KC_Lower': KC_Lower}))
    # MTM
    dfs.append(pd.DataFrame({'MTM': MTM(CLOSE)}))
    # CR
    dfs.append(pd.DataFrame({'CR': CR(CLOSE, HIGH, LOW)}))
    # BOP
    dfs.append(pd.DataFrame({'BOP': BOP(CLOSE, OPEN, HIGH, LOW)}))
    # HULLMA
    dfs.append(pd.DataFrame({'HULLMA': HULLMA(CLOSE)}))
    # COPP
    dfs.append(pd.DataFrame({'COPP': COPP(CLOSE)}))
    # ENV
    ENV_UPPER, ENV_LOWER = ENV(CLOSE)
    dfs.append(pd.DataFrame({'ENV_UPPER': ENV_UPPER, 'ENV_LOWER': ENV_LOWER}))
    # RSIH
    dfs.append(pd.DataFrame({'RSIH': RSIH(CLOSE)}))
    # HLMA
    HMA_val, LMA_val = HLMA(HIGH, LOW)
    dfs.append(pd.DataFrame({'HMA': HMA_val, 'LMA': LMA_val}))
    # TSI
    dfs.append(pd.DataFrame({'TSI': TSI(CLOSE)}))
    # BIAS36
    dfs.append(pd.DataFrame({'BIAS36': BIAS36(CLOSE)}))
    # UOS
    dfs.append(pd.DataFrame({'UOS': UOS(CLOSE, HIGH, LOW)}))
    # DZRSI
    DZRSI_Upper, DZRSI_Lower = DZRSI(CLOSE)
    dfs.append(pd.DataFrame({'DZRSI_Upper': DZRSI_Upper, 'DZRSI_Lower': DZRSI_Lower}))
    # DZCCI
    DZCCI_Upper, DZCCI_Lower = DZCCI(CLOSE, HIGH, LOW)
    dfs.append(pd.DataFrame({'DZCCI_Upper': DZCCI_Upper, 'DZCCI_Lower': DZCCI_Lower}))
    # CMF
    dfs.append(pd.DataFrame({'CMF': CMF(CLOSE, HIGH, LOW, VOL)}))
    # PPO
    PPO_val, PPO_SIGNAL = PPO(CLOSE)
    dfs.append(pd.DataFrame({'PPO': PPO_val, 'PPO_SIGNAL': PPO_SIGNAL}))
    # RWI
    RWIH_val, RWIL_val = RWI(CLOSE, HIGH, LOW)
    dfs.append(pd.DataFrame({'RWIH': RWIH_val, 'RWIL': RWIL_val}))
    # ATR
    dfs.append(pd.DataFrame({'ATR': ATR(HIGH, LOW, CLOSE)}))
    # WAD
    WAD_val, WADMA_val = WAD(CLOSE, HIGH, LOW, VOL)

    dfs.append(pd.DataFrame({'WAD': WAD_val, 'WADMA': WADMA_val}))
    # KST
    dfs.append(pd.DataFrame({'KST': KST(CLOSE)}))
    # VI
    VI_plus, VI_minus = VI(CLOSE, HIGH, LOW)
    dfs.append(pd.DataFrame({'VI_plus': VI_plus, 'VI_minus': VI_minus}))
    # DMA
    dfs.append(pd.DataFrame({'DMA': DMA(CLOSE)}))
    # MICD
    dfs.append(pd.DataFrame({'MICD': MICD(CLOSE)}))
    # PMO
    PMO_val, PMO_SIGNAL = PMO(CLOSE)
    dfs.append(pd.DataFrame({'PMO': PMO_val, 'PMO_SIGNAL': PMO_SIGNAL}))
    # RCCD
    dfs.append(pd.DataFrame({'RCCD': RCCD(CLOSE)}))
    # KAMA
    dfs.append(pd.DataFrame({'KAMA': KAMA(CLOSE)}))
    # AWS
    dfs.append(pd.DataFrame({'AWS': AWS(CLOSE)}))
    # ARBR
    AR_val, BR_val = ARBR(CLOSE, HIGH, LOW, OPEN)
    dfs.append(pd.DataFrame({'AR': AR_val, 'BR': BR_val}))
    # ADXR
    PDI, MDI, ADX_values, ADXR_values = DMI(CLOSE, HIGH, LOW, 14, 6)
    dfs.append(pd.DataFrame({'ADXR': ADXR(ADX_values)}))  # 需先计算ADX
    # SMI
    SMI_val, SMIMA_val = SMI(CLOSE, HIGH, LOW)
    dfs.append(pd.DataFrame({'SMI': SMI_val, 'SMIMA': SMIMA_val}))
    # SI
    SI_val, ASIMA_val = SI(CLOSE, HIGH, LOW, OPEN)
    dfs.append(pd.DataFrame({'SI': SI_val, 'ASIMA': ASIMA_val}))
    # DO
    dfs.append(pd.DataFrame({'DO': DO(CLOSE)}))
    # DBCD
    dfs.append(pd.DataFrame({'DBCD': DBCD(CLOSE)}))
    # CV
    dfs.append(pd.DataFrame({'CV': CV(CLOSE, HIGH, LOW)}))

    # ------------------ 表35:价格反转指标 ------------------------------
    # KDJ
    K, D, J = KDJ(CLOSE, HIGH, LOW)
    dfs.append(pd.DataFrame({'KDJ_K': K, 'KDJ_D': D, 'KDJ_J': J}))
    # RMI
    dfs.append(pd.DataFrame({'RMI': RMI(CLOSE)}))
    # SKDJ
    SKDJ_K, SKDJ_D = SKDJ(CLOSE, HIGH, LOW)
    dfs.append(pd.DataFrame({'SKDJ_K': SKDJ_K, 'SKDJ_D': SKDJ_D}))
    # CCI
    dfs.append(pd.DataFrame({'CCI': CCI(CLOSE, HIGH, LOW)}))
    # RSI
    dfs.append(pd.DataFrame({'RSI': RSI(CLOSE)}))
    # ROC
    dfs.append(pd.DataFrame({'ROC': ROC(CLOSE)}))
    # WR
    WR_val, WR1_val = WR(CLOSE, HIGH, LOW)
    dfs.append(pd.DataFrame({'WR': WR_val, 'WR1': WR1_val}))
    # STC
    dfs.append(pd.DataFrame({'STC': STC(CLOSE, HIGH, LOW)}))
    # RVI
    dfs.append(pd.DataFrame({'RVI': RVI(CLOSE)}))
    # RSIS
    dfs.append(pd.DataFrame({'RSIS': RSIS(CLOSE)}))

    # ------------------ 表36:成交量指标 ------------------------------
    # MAAMT
    dfs.append(pd.DataFrame({'MAAMT': MAAMT(VOL)}))
    # SROCVOL
    dfs.append(pd.DataFrame({'SROCVOL': SROCVOL(VOL)}))
    # PVO
    dfs.append(pd.DataFrame({'PVO': PVO(VOL)}))
    # BIASVOL
    dfs.append(pd.DataFrame({'BIASVOL': BIASVOL(VOL)}))
    # MACDVOL
    MACDVOL_val, MACDVOL_SIGNAL = MACDVOL(VOL)
    dfs.append(pd.DataFrame({'MACDVOL': MACDVOL_val, 'MACDVOL_SIGNAL': MACDVOL_SIGNAL}))
    # ROCVOL
    dfs.append(pd.DataFrame({'ROCVOL': ROCVOL(VOL)}))

    # ------------------ 表37:价量指标 ------------------------------
    # VWAP
    dfs.append(pd.DataFrame({'VWAP': VWAP(CLOSE, HIGH, LOW, VOL)}))
    # FI
    dfs.append(pd.DataFrame({'FI': FI(CLOSE, VOL)}))
    # NVI
    dfs.append(pd.DataFrame({'NVI': NVI(CLOSE, VOL)}))
    # PVT
    PVT_MA1, PVT_MA2 = PVT(CLOSE, VOL)
    dfs.append(pd.DataFrame({'PVT_MA1': PVT_MA1, 'PVT_MA2': PVT_MA2}))
    # RSIV
    dfs.append(pd.DataFrame({'RSIV': RSIV(VOL, CLOSE)}))
    # AMV
    AMV1_val, AMV2_val = AMV(OPEN, CLOSE, VOL)
    dfs.append(pd.DataFrame({'AMV1': AMV1_val, 'AMV2': AMV2_val}))
    # VRAMT
    dfs.append(pd.DataFrame({'VRAMT': VRAMT(AMOUNT, CLOSE)}))
    # WVAD
    dfs.append(pd.DataFrame({'WVAD': WVAD(CLOSE, OPEN, HIGH, LOW, VOL)}))
    # OBV
    dfs.append(pd.DataFrame({'OBV': OBV(CLOSE, VOL)}))
    # CMF
    dfs.append(pd.DataFrame({'CMF': CMF(CLOSE, HIGH, LOW, VOL)}))
    # PVI
    dfs.append(pd.DataFrame({'PVI': PVI(CLOSE, VOL)}))
    # TMF
    dfs.append(pd.DataFrame({'TMF': TMF(CLOSE, HIGH, LOW, VOL)}))
    # MFI
    dfs.append(pd.DataFrame({'MFI': MFI(CLOSE, HIGH, LOW, VOL)}))
    # ADOSC
    dfs.append(pd.DataFrame({'ADOSC': ADOSC(AD(CLOSE, HIGH, LOW, VOL))}))  # 需先计算AD
    # VAO
    VAO_MA1, VAO_MA2 = VAO(CLOSE, HIGH, LOW, VOL)
    dfs.append(pd.DataFrame({'VAO_MA1': VAO_MA1, 'VAO_MA2': VAO_MA2}))
    # VR
    dfs.append(pd.DataFrame({'VR': VR(VOL, CLOSE)}))
    # KO
    dfs.append(pd.DataFrame({'KO': KO(CLOSE, HIGH, LOW, VOL)}))
    # EMV
    dfs.append(pd.DataFrame({'EMV': EMV(CLOSE, HIGH, LOW, VOL)}))

    # ------------------ 表38:大盘指标 ------------------------------
    # 需外部提供UP_STOCK, DOWN_STOCK, UP_VOLUME, DOWN_VOLUME
    # STIX
    # dfs.append(pd.DataFrame({'STIX': STIX(UP_STOCK, DOWN_STOCK)}))
    # # MIO
    # dfs.append(pd.DataFrame({'MIO': MIO(UP_STOCK, DOWN_STOCK)}))
    # # ADIO
    # dfs.append(pd.DataFrame({'ADIO': ADIO(UP_STOCK, DOWN_STOCK)}))
    # # MCL
    # dfs.append(pd.DataFrame({'MCL': MCL(UP_STOCK, DOWN_STOCK)}))
    # # ADIPO
    # dfs.append(pd.DataFrame({'ADIPO': ADIPO(UP_STOCK, DOWN_STOCK)}))
    # # ADVR
    # dfs.append(pd.DataFrame({'ADVR': ADVR(UP_VOLUME, DOWN_VOLUME)}))
    # # ADVPO
    # dfs.append(pd.DataFrame({'ADVPO': ADVPO(UP_VOLUME, DOWN_VOLUME)}))
    # # ADR
    # dfs.append(pd.DataFrame({'ADR': ADR(UP_STOCK, DOWN_STOCK)}))
    # # CVI
    # dfs.append(pd.DataFrame({'CVI': CVI(UP_VOLUME, DOWN_VOLUME)}))
    # # BT
    # dfs.append(pd.DataFrame({'BT': BT(UP_STOCK, DOWN_STOCK)}))
    # # TRIN
    # dfs.append(pd.DataFrame({'TRIN': TRIN(UP_STOCK, DOWN_STOCK, UP_VOLUME, DOWN_VOLUME)}))

    # 合并所有结果
    df_all = pd.concat(dfs, axis=1)
    return df_all.round(3)


if __name__ == '__main__':
    # 示例数据加载（需包含完整字段）
    df = pd.read_csv('002041.csv').dropna().reset_index(drop=True)
    # 补充大盘指标所需数据（需根据实际情况提供）
    df_new = GF_stock(df)
    print(df_new.head(10))