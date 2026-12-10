# ZundaAudioMac

BlackHole に送った Mac の再生音から歌声を分離し、ずんだもんや登録した RVC モデルで変換して、伴奏と一緒にヘッドホンなどへ再生します。分離・変換・音響処理は Mac 上で実行します。

## 起動

1. Finder で同梱の `ZundaAudioMac.app` を開きます。初回に macOS からオーディオ入力へのアクセスを求められたら許可します。
2. macOS の「システム設定 → サウンド → 出力」で **BlackHole 2ch** または **BlackHole 16ch** を選びます。この Mac には 16ch があり、先頭の2チャンネルをステレオ入力として使います。通常のシステム出力先を BlackHole 単体にすると、音楽プレーヤーの変換前の音声が直接スピーカーへ流れません。
3. アプリで BlackHole と物理的な再生先を選び、**ライブ**で「変換を開始」を押します。モデル読み込みを終えてから Spotify やブラウザで再生を開始します。模擬入力から CoreAudio 出力までの測定では、変換音が出るまで約17秒でした。
4. 終了後はアプリを停止し、macOS のサウンド出力先を普段使うデバイスに戻します。

BlackHole と再生先は「Audio MIDI設定」で 48,000 Hz を選ぶと設定を揃えやすくなります。44,100 Hz も選べます。機器を接続し直したら、入力・再生先の選択欄を開くか「変換を開始」を押すと一覧が更新されます。Finder からの起動が難しい場合は `ZundaAudioMac.command` で GUI を起動できます。その場合の入力権限は、macOS が実行元として表示するアプリに付与します。BlackHole の配布元と設定方法を確認できます。[BlackHole 公式](https://github.com/ExistentialAudio/BlackHole)

### 実行中なのに音が出ない場合

BlackHole の取り込みには、macOS の「プライバシーとセキュリティ → マイク」の許可が必要です。VS Code の統合ターミナルから起動した場合、macOS は VS Code 側の許可を検査します。Finder から `ZundaAudioMac.app` を直接起動すると、ZundaAudioMac 自身の許可を設定できます。

システム出力が BlackHole の間は、Mac の音量キーやコントロールセンターの音量操作が BlackHole 側に効きます。「Audio MIDI設定」で BlackHole を選び、音量を 1.0（0 dB）にしてください。聞こえる音量はヘッドホン本体で調整します。

### 処理設定

| 設定 | 処理経路 | 用途 |
| --- | --- | --- |
| ライブ | BS-RoFormer ViperX 1297 → RVC-MLX | 通常の連続再生 |
| デュエット | BS-RoFormer → MedleyVox 系の2歌声分離 → 各声を RVC-MLX | デュエットの試聴。推定した第2声が弱いか、2声が強く相関する場合は1声として処理 |
| 高品質 | BS-RoFormer → Karaoke で主声とバックに分離 → De-Reverb-Echo → 各声を RVC-MLX → 残響再構成 | ファイル変換、分離と残響の比較 |

ライブ処理は12秒の窓を10秒ごとに更新し、2秒をコサインクロスフェードします。入力・出力のバッファは上限付きです。処理が間に合わない箇所では無音を出力し、滞留が上限に達すると取り込み位置を更新します。変換の例外が発生した場合は再生を停止します。伴奏に混ざった歌声の残留量は分離性能に依存します。

設定ファイルの `ensemble` と `ensemble_config` を指定すると、Mel-Band RoFormer INSTV7N と ViperX 1297 の平均を比較できます。検証した区間では ViperX 単体の方が元の歌声の残留量が少なかったため、高品質設定も ViperX 単体を既定にしています。

デュエットと高品質では、重複区間の波形相関を使ってチャンク間の歌声を対応付けます。Karaoke のバック側に含まれる複数のハモリやコーラスは、まとまったステムとして処理されます。各トラックの音量、広い周波数帯域の傾き、左右定位を原曲のボーカルに合わせます。高品質設定では、残響除去後の信号と残差からステレオのインパルス応答を推定します。信頼度が低い場合は、残差から得た減衰と広がりに基づいて残響を合成します。ライブ設定ではステレオから観測できる遅延成分に絞ります。ログには歌声対伴奏のラウドネス比、定位、残響の推定値、音響処理時間が表示されます。曲間の長い無音とキャプチャ途切れを検出した場合は推定をリセットします。

モデルの実装と重みの出典。[MLX Audio Separator](https://github.com/ssmall256/mlx-audio-separator) · [RVC-MLX](https://github.com/Acelogic/Retrieval-based-Voice-Conversion-MLX) · [MedleyVox](https://github.com/jeonchangbin49/MedleyVox) · [使用した2歌声モデル](https://huggingface.co/Cyru5/MedleyVox) · [既存ずんだもんRVCモデルの利用条件](https://huggingface.co/kuwacom/RVC-Models)

摩擦音は音声の周期性と複数の周波数帯域を使って検出し、無声音の ContentVec 特徴を保護します。高品質設定では、残響除去後のボーカルを参照して不足している摩擦音を合成します。伴奏の帯域分布に応じて、有声区間で埋もれやすい帯域や弱いフレーズを控えめに補正します。推定した残響は後半の広がりを調整します。音量マッチングの後で、全ボーカルの直接音と残響に +4 dB を適用します。ピークが上限を超える箇所ではボーカル全体を短時間抑えます。

### RVCモデルの登録と切り替え

初期モデルは「ずんだもん」です。「モデルを追加…」から推論用の `.pth` を選ぶと、同じ名前の `.index` があれば併せて登録します。別名のインデックスは選択ダイアログから指定でき、キャンセルするとインデックスなしで登録します。初回にMLX形式への変換と音域の試験を行い、`models/voices/` にキャッシュします。処理中にドロップダウンで選び直すと、次の処理窓から切り替わります。「使用中のRVCモデル」は処理側で読み込みが完了した時点で更新されます。

標準ContentVec 768次元・F0付き HiFi-GAN NSF の RVC v2 を読み込みます。32／40 kHzの学習済みモデルと、公式48 kHzのベース重みから作った推論用ファイルで変換を検証しています。RVC v1、F0なし、独自埋め込み器や別のボコーダー、学習再開用ファイルにはエラーを表示します。外部モデルの音域試験で十分な安定範囲が得られた場合、そこから外れた持続音を一時的に補正します。

48 kHz・標準ContentVec・単一話者のHSVC推論用モデルも、同じ画面で追加・選択できます。インデックス選択はキャンセルします。登録時に重みの読み込みと音域試験を行い、推論時は既存のMLXでContentVecとF0を取得し、HSVCの波形生成をCPUで行います。[HSVC公式実装](https://github.com/IAHispano/HSVC/tree/bd9e699fe02dcf34d7e0bf0011df5fae8c1d0a37)

## CLI

プロジェクト直下で実行します。モデルはメモリに読み込まれ、ライブの入力音声はディスクに保存されません。ファイル変換では一時領域にデコードした音声を置き、実行終了時に消去します。

```sh
.venv/bin/zundaaudiomac doctor
.venv/bin/zundaaudiomac devices
.venv/bin/zundaaudiomac register-voice /path/to/voice.pth --index /path/to/voice.index
.venv/bin/zundaaudiomac live --input "BlackHole 16ch" --output 2
.venv/bin/zundaaudiomac render input.m4a output/converted.wav  # 必要に応じて --model 登録時のID
.venv/bin/zundaaudiomac --config config/quality.toml render input.m4a output/quality.wav --seconds 30
.venv/bin/zundaaudiomac score estimated-instrumental.wav reference-instrumental.wav --vocal-reference original-vocal.wav
```

例の `2` はこの Mac で確認した内蔵スピーカーのIDです。環境に応じてヘッドホンの名前またはIDを指定してください。既存ファイルは上書きしません。SDR・SI-SDR の比較には時間軸が揃ったステムを使います。推定伴奏と正解伴奏の差から、元ボーカルと相関する残留量も計算できます。

### Spotifyの曲ごとに移調量を固定する

SpotifyのMacアプリで曲を再生し、プロジェクト直下で次のコマンドを実行します。macOSからSpotifyを操作する許可を求められたら許可してください。設定は「システム設定 → プライバシーとセキュリティ → オートメーション」で確認できます。FinderからZundaAudioMacを起動する場合とターミナルから実行する場合では、許可を求められるアプリが異なることがあります。

```sh
.venv/bin/zundaaudiomac spotify-track
.venv/bin/zundaaudiomac register-song-range "$TRACK_ID" --range G3 C5
.venv/bin/zundaaudiomac register-song-range "$TRACK_ID" --vocals /path/to/full-song-vocals.wav
```

`$TRACK_ID` には表示された `track_id` またはSpotifyの曲の共有URLを入れます。登録方法はどちらか一方です。最低音と最高音が既知なら `--range` を使います。同じバージョンの曲のボーカルステムを持っていれば、`--vocals` でRMVPEが音域をローカル解析し、各音の歌唱時間も考慮します。登録データは `models/spotify-ranges.sqlite3` に保存され、同じIDで再登録すると次の再生から反映されます。

ライブでずんだもんを選ぶと、登録曲は A3〜D5 に入る歌唱時間が最大になる半音数を、曲の頭から終わりまで主旋律・ハモリに共通で使います。範囲指定の場合は最低音と最高音の間を均等に扱います。変換後の歌声は逆移調して伴奏と原曲のキーで合成します。曲IDを取得できない場合や未登録の曲では、従来の音域補正が動作します。

## 別の Apple Silicon Mac での準備

Apple Silicon・macOS 26、`uv`、`ffmpeg`、Rubber Band 3以降、BlackHole が必要です。アプリの再ビルドには Swift コンパイラが必要です。この Mac では依存関係とモデルをセットアップ済みです。

```sh
brew install rubberband
scripts/setup.sh /path/to/Applio
scripts/build_app.sh
```

初回の準備では、指定した Applio に保存されている ContentVec、RMVPE、RVC v2 のモデルとインデックスを使い、RoFormer と歌手分離の重みが未配置なら取得します。既存 Applio の相対パスは `../voice-character/Applio` が既定です。アプリ本体はプロジェクト直下に置きます。別の Mac へ移す際はプロジェクトとローカルモデルをコピーし、新しい Mac で `.venv` を作り直してください。

ライブ設定の `index_rate`、`pitch`、ミックスゲイン、ゲート閾値は TOML で調整できます。既定の `pitch = 0` は一律の移調を加えません。標準ずんだもんは A3〜D5（約220〜587 Hz）を一時移調の目安とし、外部モデルは登録時に測ったモデル別の範囲を使います。範囲から外れた持続音は一時的に補正し、変換後に Rubber Band R3 のフォルマント保持処理で原曲の音程へ戻します。外部の多人数分離を接続する場合は `singer_splitter = "module:function"` を指定します。関数は `(frames, 2)` のステレオ配列とサンプルレートを受け取り、時間長を維持したステレオステムの列を返します。

## 実測

MacBook Air M5 / 24 GB / macOS 26.7.3。RTF はチャンク処理時間を10秒の更新間隔で割った値です。実測の詳細は [検証記録](VALIDATION.md) に記載しています。
