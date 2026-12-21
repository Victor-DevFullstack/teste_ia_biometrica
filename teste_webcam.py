import os

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from pathlib import Path
import threading
import time
import cv2
import numpy as np
from deepface import DeepFace

PASTA_ROSTOS = Path(__file__).resolve().parent / "rostos"
EXTENSOES = {".jpg", ".jpeg", ".png"}
MODELO = "Facenet"
DETECTOR = "opencv"
LIMITE_DISTANCIA = 0.40  # Distancia cosseno padrao do DeepFace para Facenet
INTERVALO_REVERIFICACAO = 0.8  # Segundos entre novas verificacoes com o rosto na tela
TOLERANCIA_SEM_ROSTO = 0.6  # Segundos sem rosto antes de limpar o status

if not hasattr(cv2, "CascadeClassifier"):
    raise SystemExit(
        "Seu OpenCV esta sem CascadeClassifier. "
        'Instale a versao 4 com: python -m pip install --no-cache-dir "opencv-python<5"'
    )

if not PASTA_ROSTOS.exists():
    raise SystemExit(f"Pasta '{PASTA_ROSTOS}' nao encontrada.")

pessoas = [
    (arq.stem, str(arq))
    for arq in sorted(PASTA_ROSTOS.iterdir())
    if arq.is_file() and arq.suffix.lower() in EXTENSOES
]

if not pessoas:
    raise SystemExit("Coloque pelo menos uma foto (.jpg ou .png) na pasta 'rostos'.")

detector = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)
if detector.empty():
    raise SystemExit("Nao foi possivel carregar o haarcascade_frontalface_default.xml.")

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit(
        "Nao foi possivel abrir a webcam. Feche outros apps que a estejam usando."
    )

print(f"{len(pessoas)} foto(s) de referencia: {[nome for nome, _ in pessoas]}")

estado_lock = threading.Lock()
novo_frame_event = threading.Event()
parar_event = threading.Event()

estado = {
    "carregando": True,
    "erro_fatal": None,
    "texto": "Carregando modelo e fotos de referencia...",
    "cor": (0, 255, 255),
    "verificando": False,
    "frame_pendente": None,
    "geracao_pendente": 0,
    "geracao_atual": 0,
    "identificado": None,
    "ultima_verificacao": 0.0,
}


def distancia_cosseno(emb1: np.ndarray, emb2: np.ndarray) -> float:
    norma1 = np.linalg.norm(emb1)
    norma2 = np.linalg.norm(emb2)
    if norma1 == 0 or norma2 == 0:
        return float("inf")
    return float(1.0 - np.dot(emb1, emb2) / (norma1 * norma2))


def worker_reconhecimento() -> None:
    """Thread dedicada para manter TensorFlow/DeepFace isolados em uma unica thread."""
    referencias: list[tuple[str, np.ndarray]] = []

    for nome, caminho_foto in pessoas:
        if parar_event.is_set():
            return
        try:
            resultado = DeepFace.represent(
                img_path=caminho_foto,
                model_name=MODELO,
                detector_backend=DETECTOR,
                enforce_detection=True,
            )
            if resultado:
                emb = np.array(resultado[0]["embedding"], dtype=np.float32)
                referencias.append((nome, emb))
                print(f"Referencia carregada: {nome}")
        except ValueError:
            print(f"Aviso: nenhum rosto detectado na foto de referencia '{nome}'.")
        except Exception as erro:
            print(f"Erro ao carregar '{nome}': {erro}")

    if parar_event.is_set():
        return

    if not referencias:
        with estado_lock:
            estado["carregando"] = False
            estado["erro_fatal"] = "Nenhum rosto valido foi encontrado nas fotos de referencia."
        return

    with estado_lock:
        estado["carregando"] = False
        estado["texto"] = "Aguardando rosto..."
        estado["cor"] = (255, 255, 255)

    while not parar_event.is_set():
        novo_frame_event.wait(timeout=0.1)
        if parar_event.is_set():
            break

        with estado_lock:
            novo_frame_event.clear()
            frame_para_analise = estado["frame_pendente"]
            geracao = estado["geracao_pendente"]
            estado["frame_pendente"] = None
            if frame_para_analise is None:
                estado["verificando"] = False
                continue

        melhor_nome = None
        novo_texto = "Rosto nao confirmado"
        nova_cor = (0, 165, 255)

        try:
            resultados = DeepFace.represent(
                img_path=frame_para_analise,
                model_name=MODELO,
                detector_backend=DETECTOR,
                enforce_detection=True,
            )
            rosto_principal = max(
                resultados,
                key=lambda r: (
                    r.get("facial_area", {}).get("w", 0)
                    * r.get("facial_area", {}).get("h", 0)
                ),
            )
            emb_frame = np.array(rosto_principal["embedding"], dtype=np.float32)
            menor_distancia = float("inf")

            for nome, emb_ref in referencias:
                dist = distancia_cosseno(emb_frame, emb_ref)
                match = dist <= LIMITE_DISTANCIA
                print(
                    f"Comparado com {nome} | match={match} "
                    f"| dist={dist:.3f} (limite={LIMITE_DISTANCIA:.3f})"
                )
                if match and dist < menor_distancia:
                    menor_distancia = dist
                    melhor_nome = nome

            if melhor_nome:
                novo_texto = f"Identificado: {melhor_nome} (dist: {menor_distancia:.2f})"
                nova_cor = (0, 255, 0)
            else:
                novo_texto = "Desconhecido"
                nova_cor = (0, 0, 255)
        except ValueError:
            print("Rosto nao confirmado pela IA. Melhore a luz ou aproxime o rosto.")
        except Exception as erro:
            print(f"Erro na verificacao: {erro}")
            novo_texto = "Erro na verificacao"
            nova_cor = (0, 0, 255)

        with estado_lock:
            # Descarta o resultado se a pessoa saiu da frente da camera durante a analise
            if not parar_event.is_set() and geracao == estado["geracao_atual"]:
                estado["texto"] = novo_texto
                estado["cor"] = nova_cor
                estado["identificado"] = melhor_nome
                estado["ultima_verificacao"] = time.monotonic()
            estado["verificando"] = False


thread_ia = threading.Thread(target=worker_reconhecimento, daemon=True)
thread_ia.start()

ultimo_rosto_visto = None
erro_fatal = None

try:
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Copia limpa antes de desenhar retangulo e texto
        frame_limpo = frame.copy()

        cinza = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        rostos = detector.detectMultiScale(cinza, scaleFactor=1.2, minNeighbors=5)
        tem_rosto = len(rostos) > 0
        agora = time.monotonic()

        with estado_lock:
            if estado["erro_fatal"]:
                erro_fatal = estado["erro_fatal"]
                break

            if not estado["carregando"]:
                if tem_rosto:
                    ultimo_rosto_visto = agora
                    pode_verificar = (
                        not estado["verificando"]
                        and estado["frame_pendente"] is None
                        and (
                            estado["ultima_verificacao"] == 0.0
                            or agora - estado["ultima_verificacao"] >= INTERVALO_REVERIFICACAO
                        )
                    )
                    if pode_verificar:
                        estado["frame_pendente"] = frame_limpo
                        estado["geracao_pendente"] = estado["geracao_atual"]
                        estado["verificando"] = True
                        estado["ultima_verificacao"] = agora
                        if estado["texto"] == "Aguardando rosto...":
                            estado["texto"] = "Identificando..."
                            estado["cor"] = (0, 255, 255)
                        novo_frame_event.set()
                elif (
                    ultimo_rosto_visto is not None
                    and agora - ultimo_rosto_visto >= TOLERANCIA_SEM_ROSTO
                ):
                    ultimo_rosto_visto = None
                    estado["geracao_atual"] += 1
                    estado["frame_pendente"] = None
                    estado["identificado"] = None
                    estado["ultima_verificacao"] = 0.0
                    estado["texto"] = "Aguardando rosto..."
                    estado["cor"] = (255, 255, 255)

            texto_status = estado["texto"]
            cor_status = estado["cor"]

        for (x, y, w, h) in rostos:
            cv2.rectangle(frame, (x, y), (x + w, y + h), cor_status, 2)

        cv2.putText(
            frame,
            texto_status,
            (15, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            cor_status,
            2,
            cv2.LINE_AA,
        )
        cv2.imshow("Teste Reconhecimento Facial", frame)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla in (ord("q"), ord("Q")):
            break
finally:
    parar_event.set()
    novo_frame_event.set()
    thread_ia.join(timeout=2.0)
    cap.release()
    cv2.destroyAllWindows()

if erro_fatal:
    raise SystemExit(erro_fatal)