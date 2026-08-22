# MD関連の各種変換を行う関数
# <使用例>に関数への具体的な引数の渡し方が載っている
# pip install pandas matplotlib pymatgen pymatgen-analysis-diffusion ase netCDF4

import ase.io
import matplotlib.pyplot as plt
import netCDF4 as nc
import os
import pandas as pd
from pymatgen.analysis.diffusion.aimd.pathway import ProbabilityDensityAnalysis
from pymatgen.analysis.diffusion.analyzer import DiffusionAnalyzer
from pymatgen.io.vasp.outputs import Xdatcar

def conv_TRAJ_to_XDATCAR(input_filepath, output_filepath, process_interval = 1):
    """
        .trajをXDATCARに変換する
            * input_filepath : 入力XDATCARのファイルパス
            * output_filepath : 出力.vaspのファイルパス
            * process_interval : データ取得を行うステップ間隔
    """

    print("made by N.Aoki et al. Yashima Group")
    print(".trajから.XDATCARへの変換処理を開始します...")

    images = ase.io.read(input_filepath, index=f"::{process_interval}", format=None)
    if not isinstance(images, list):
        images = [images]   
    ase.io.write(output_filepath, images)
    print(".trajから.XDATCARへの変換が完了しました")

def conv_XDATCAR_to_VASP(input_filepath, output_filepath, specie, temperature, time_step = 1, process_interval = 1):
    """
        XDATCARを.vaspに変換する
            * input_filepath : 入力XDATCARのファイルパス
            * output_filepath : 出力.vaspのファイルパス
            * specie : 注目する元素
            * temperature : シミュレーションの温度（K）
            * time_step : 時間ステップ（fs）
            * process_interval : データ取得を行うステップ間隔
    """

    print("made by K.Saito et al. Yashima Group")
    print("XDATCARから.vaspへの変換処理を開始します...")
    xdatcar = Xdatcar(input_filepath)
    traj = xdatcar.structures

    # disp: 拡散の閾値距離（angstrom）
    # specie: 注目する元素
    # temperature: シミュレーションの温度（K）
    # time_step: 時間ステップ（fs）
    # min_obs: 最小観測数
    # step_skip: スキップするステップ数
    diff = DiffusionAnalyzer.from_structures(
        traj,
        specie,
        temperature,
        time_step,
        min_obs = 2,
        step_skip = process_interval
    )

    # DiffusionAnalyzerを使用してProbabilityDensityAnalysisを作成
    # interval: 空間グリッドの間隔（angstrom）
    # species: 密度分布を計算する元素
    pda = ProbabilityDensityAnalysis.from_diffusion_analyzer(
        diff, interval=0.5, species=[specie]
    )

    # CHGCAR形式で密度分布を保存
    pda.to_chgcar(filename = output_filepath)
    print("XDATCARから.vaspへの変換が完了しました")

def conv_mda_to_csv(input_filepath, output_filepath, step_interval=1):
    """ 
    .mdaファイルをcsvファイルに変換する
        * input_filepath : 入力.mdaのファイルパス
        * output_filepath : 出力csvのファイルパス
        * step_interval : データを抽出するステップ間隔
    """

    print("made by S.Masuyama et al. Yashima Group")
    print(f".mdaからcsvファイルへの変換処理を開始します...")

    try:
        with nc.Dataset(input_filepath, 'r') as ds:
            # 時間軸の取得 [ps] （[::step_interval] で指定ステップごとに間引く）
            time = ds.groups['msd'].groups['axes'].variables['time'][::step_interval]
            
            # MSDデータの取得と単位変換 (nm^2 -> A^2)
            msd_group = ds.groups['msd']
            msd_data = {}
            
            # 各元素をループで取得(変数名が 'axes' 以外のものを対象にする)
            for var_name in msd_group.variables:
                if var_name not in ['axes', 'total']:
                    # データ取得時に [::step_interval] を適用して A^2 単位に変換
                    msd_data[f"{var_name}(A^2)"] = msd_group.variables[var_name][::step_interval] * 100.0
            
            # DataFrameの作成
            df = pd.DataFrame(msd_data, index=time)
            df.index.name = "Time(ps)"
            
            # CSV保存
            output_path = os.path.join(output_filepath)
            df.to_csv(output_path)
            print(".mdaからcsvファイルへの変換が完了しました！")

    except Exception as e:
        print(f"エラーが発生しました: {e}")

def check_csv(input_filepath):
    """conv_mda_to_csv()で作成されたcsvファイルをチェック"""
    df = pd.read_csv(input_filepath, index_col=0)

    plt.figure(figsize=(8, 5))
    for col in df.columns:
        plt.plot(df.index, df[col], label=col)
    
    plt.title("Mean Square Displacement (MSD)")
    plt.xlabel("Time (ps)")
    plt.ylabel("MSD ($A^2$)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

if __name__ == "__main__":

    """
        <使用例>
        conv_TRAJ_to_XDATCAR("test.traj","XDATCAR")
        conv_XDATCAR_to_VASP("XDATCAR","test.vasp","O",1000,10)
        conv_mda_to_csv("test.mda","result.csv")
        check_csv("result.csv")
    """
