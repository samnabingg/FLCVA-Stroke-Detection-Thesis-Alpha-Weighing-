# ring_node.py — MEMORY-OPTIMIZED FOR JETSON ORIN NANO (KERAS 3.x)
# Strict Ring Federated Learning for 4 Hospital Nodes (2-Class Classification)
# FIXED:
# 1. Only accepts model from predecessor in ring
# 2. Uses queue for received models (no overwrite)
# 3. Fixed CSV logging
# 4. Added round timing + total elapsed timing
# 5. Added startup diagnostics
# 6. Safer socket handling

import tensorflow as tf
from tensorflow import keras
from model import create_model, IMG_SIZE, BATCH_SIZE
from sklearn.utils.class_weight import compute_class_weight
import numpy as np
import socket
import pickle
import threading
import time
import os
import gc
import shutil
import csv
from datetime import datetime
from shutil import copyfile
from pathlib import Path
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ============== CRITICAL: TF MEMORY CONFIGURATION ==============
gpus = tf.config.list_physical_devices("GPU")
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)

        tf.config.set_logical_device_configuration(
            gpus[0],
            [tf.config.LogicalDeviceConfiguration(memory_limit=1536)]  # 1.5GB GPU cap
        )
        print("✓ GPU memory growth enabled")
    except RuntimeError as e:
        print(f"GPU config error: {e}")

# ============== CONFIG — CHANGE ONLY THESE 3 PER DEVICE ==============
# peer 0
# PEER_ID = 0
# MY_IP = "150.201.166.181"
# MY_PORT = 8096
#
# peer 1
# PEER_ID = 1
# MY_IP = "150.201.167.226"
# MY_PORT = 8096
#
# peer 2
# PEER_ID = 2
# MY_IP = "150.201.167.244"
# MY_PORT = 8096
#
# peer 3
# PEER_ID = 3
# MY_IP = "150.201.167.245"
# MY_PORT = 8096

PEER_ID = 3
MY_IP = "150.201.167.245"
MY_PORT = 8099

# IMPORTANT: This exact RING list must be IDENTICAL on all 4 devices
RING = [
    "150.201.166.181",  # peer 0
    "150.201.167.226",  # peer 1
    "150.201.167.244",  # peer 2
    "150.201.167.245"   # peer 3
]

NUM_PEERS = len(RING)
NEIGHBOR = RING[(PEER_ID + 1) % NUM_PEERS]       # send to next
PREDECESSOR = RING[(PEER_ID - 1) % NUM_PEERS]    # receive only from previous

LOCAL_EPOCHS = 2
TOTAL_ROUNDS = 15
EVAL_INTERVAL = 5

# ============== GATING + AGGREGATION CONFIG ==============
ALPHA_BLEND = 0.7
MIN_DELTA_ACC = 0.002
MIN_DELTA_LOSS = 0.002
MAX_DROP_ACC = 0.001
VAL_STEPS_GATE = None

SEND_TIMEOUT = 5
RECEIVE_TIMEOUT = 15
POST_SEND_WAIT = 3
SEND_RETRIES = 3
RECV_BUF = 8192

# ============== DATA CONFIG ==============
NODE_DATA_DIR = f"node_{PEER_ID}"
TRAIN_RATIO = 0.7
VALID_RATIO = 0.15
TEST_RATIO = 0.15

classes = ["NORMAL BRAIN", "STROKE"]

# ============== LOGGING SETUP ==============
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

LOG_FILE = f"{LOG_DIR}/node_{PEER_ID}_training_log.csv"

if not os.path.exists(LOG_FILE):
    with open(LOG_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "timestamp",
            "node_id",
            "round",
            "train_loss",
            "train_acc",
            "val_loss",
            "val_acc",
            "received_model",
            "accepted_model",
            "incoming_sender",
            "incoming_val_acc",
            "incoming_val_loss",
            "blend_alpha",
            "send_success",
            "test_acc",
            "test_precision",
            "test_recall",
            "test_auc",
            "round_time_sec",
            "time_elapsed_sec"
        ])


def log_metrics(
    round_num,
    train_loss,
    train_acc,
    val_loss,
    val_acc,
    received_flag,
    accepted_flag,
    incoming_sender,
    incoming_val_acc,
    incoming_val_loss,
    send_success,
    test_acc,
    test_precision,
    test_recall,
    test_auc,
    round_time,
    time_elapsed
):
    with open(LOG_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.now().isoformat(),
            PEER_ID,
            round_num,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
            received_flag,
            accepted_flag,
            incoming_sender,
            incoming_val_acc,
            incoming_val_loss,
            ALPHA_BLEND,
            send_success,
            test_acc,
            test_precision,
            test_recall,
            test_auc,
            round_time,
            time_elapsed
        ])


print(f"\n{'='*70}")
print(f"STRICT RING VALIDATION-GATED ALPHA-BLENDED NODE - PEER {PEER_ID}")
print(f"Data Directory: {NODE_DATA_DIR}/")
print(f"My IP: {MY_IP}")
print(f"My Port: {MY_PORT}")
print(f"Neighbor (send to): {NEIGHBOR}")
print(f"Predecessor (receive from): {PREDECESSOR}")
print(f"Aggregation: alpha blending (alpha={ALPHA_BLEND})")
print(f"Ring: {RING}")
print(f"{'='*70}")

# ============== DATA PREPARATION ==============
def prepare_data_splits():
    temp_dir = f"temp_node_{PEER_ID}"
    train_dir = os.path.join(temp_dir, "train")
    valid_dir = os.path.join(temp_dir, "valid")
    test_dir = os.path.join(temp_dir, "test")

    if os.path.exists(temp_dir):
        shutil.rmtree(temp_dir)

    for d in [train_dir, valid_dir, test_dir]:
        for c in classes:
            os.makedirs(os.path.join(d, c), exist_ok=True)

    normal_dir = os.path.join(NODE_DATA_DIR, "normal")
    stroke_dir = os.path.join(NODE_DATA_DIR, "stroke")

    normal_images = []
    stroke_images = []

    if os.path.exists(normal_dir):
        normal_images = (
            list(Path(normal_dir).glob("*.jpg")) +
            list(Path(normal_dir).glob("*.jpeg")) +
            list(Path(normal_dir).glob("*.png")) +
            list(Path(normal_dir).glob("*.JPG")) +
            list(Path(normal_dir).glob("*.JPEG")) +
            list(Path(normal_dir).glob("*.PNG"))
        )

    if os.path.exists(stroke_dir):
        stroke_images = (
            list(Path(stroke_dir).glob("*.jpg")) +
            list(Path(stroke_dir).glob("*.jpeg")) +
            list(Path(stroke_dir).glob("*.png")) +
            list(Path(stroke_dir).glob("*.JPG")) +
            list(Path(stroke_dir).glob("*.JPEG")) +
            list(Path(stroke_dir).glob("*.PNG"))
        )

    print(f"  Found {len(normal_images)} normal images")
    print(f"  Found {len(stroke_images)} stroke images")

    if len(normal_images) == 0 or len(stroke_images) == 0:
        raise RuntimeError(
            f"No images found in {NODE_DATA_DIR}/normal or {NODE_DATA_DIR}/stroke. "
            f"Please check dataset placement."
        )

    np.random.seed(PEER_ID)

    for img_list, class_name in [(normal_images, "NORMAL BRAIN"),
                                 (stroke_images, "STROKE")]:
        np.random.shuffle(img_list)
        n = len(img_list)

        n_train = int(n * TRAIN_RATIO)
        n_valid = int(n * VALID_RATIO)

        train_imgs = img_list[:n_train]
        valid_imgs = img_list[n_train:n_train + n_valid]
        test_imgs = img_list[n_train + n_valid:]

        for img_path in train_imgs:
            copyfile(img_path, os.path.join(train_dir, class_name, img_path.name))
        for img_path in valid_imgs:
            copyfile(img_path, os.path.join(valid_dir, class_name, img_path.name))
        for img_path in test_imgs:
            copyfile(img_path, os.path.join(test_dir, class_name, img_path.name))

    print(
        f"  Split: {TRAIN_RATIO*100:.0f}% train, "
        f"{VALID_RATIO*100:.0f}% valid, "
        f"{TEST_RATIO*100:.0f}% test"
    )
    return temp_dir, train_dir, valid_dir, test_dir


temp_dir, TRAIN_DIR, VALID_DIR, TEST_DIR = prepare_data_splits()

# ============== LOAD DATA WITH GENERATORS ==============
def get_generators():
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.15,
        zoom_range=0.2,
        horizontal_flip=True,
        brightness_range=[0.7, 1.3],
        fill_mode="nearest"
    )

    valid_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

    train_gen = train_datagen.flow_from_directory(
        TRAIN_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=classes,
        shuffle=True
    )

    valid_gen = valid_datagen.flow_from_directory(
        VALID_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=classes,
        shuffle=False
    )

    test_gen = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        class_mode="categorical",
        classes=classes,
        shuffle=False
    )

    return train_gen, valid_gen, test_gen


print("\nComputing class weights...")
train_gen, valid_gen, test_gen = get_generators()

if len(train_gen.classes) == 0:
    raise RuntimeError("No training images found after split. Please check dataset.")

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_gen.classes),
    y=train_gen.classes
)
class_weights_dict = dict(enumerate(class_weights))
print(f"  Class weights: {class_weights_dict}")

print(f"\n  ✓ Training images:   {len(train_gen.filenames)}")
print(f"  ✓ Validation images: {len(valid_gen.filenames)}")
print(f"  ✓ Test images:       {len(test_gen.filenames)}")

# ============== MODEL ==============
print("\nInitializing lightweight model...")
model = create_model()
print("  ✓ Model created")

# ============== RECEIVED MODEL QUEUE ==============
received_models = []
lock = threading.Lock()

# ============== MODEL WEIGHT FUNCTIONS ==============
def get_model_weights():
    return model.get_weights()


def set_model_weights(weights):
    model.set_weights(weights)
    gc.collect()


def blend_weights(local_weights, recv_weights, alpha):
    blended = []
    for lw, rw in zip(local_weights, recv_weights):
        blended.append((1.0 - alpha) * lw + alpha * rw)
    return blended


def gate_eval(candidate_weights):
    old_weights = get_model_weights()

    try:
        set_model_weights(candidate_weights)
        valid_gen.reset()
        results = model.evaluate(valid_gen, steps=VAL_STEPS_GATE, verbose=0)
        cand_loss = float(results[0])
        cand_acc = float(results[1])
    finally:
        set_model_weights(old_weights)

    return cand_loss, cand_acc


# ============== SEND & RECEIVE LOGIC ==============
def send_model():
    payload = {
        "sender": PEER_ID,
        "timestamp": time.time(),
        "weights": get_model_weights()
    }

    try:
        serialized = pickle.dumps(payload, protocol=pickle.HIGHEST_PROTOCOL)

        for attempt in range(1, SEND_RETRIES + 1):
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.settimeout(SEND_TIMEOUT)
                    s.connect((NEIGHBOR, MY_PORT))
                    s.sendall(serialized)

                print(f"→ Sent model to {NEIGHBOR} ({len(serialized)//1024} KB)")
                del serialized
                gc.collect()
                return True

            except Exception as e:
                print(f"⚠ Send attempt {attempt}/{SEND_RETRIES} failed: {e}")
                time.sleep(1)

        return False

    except Exception as e:
        print(f"⚠ Send failed before connect: {e}")
        return False


def receive_thread():
    global received_models

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind(("0.0.0.0", MY_PORT))
        s.listen(5)

        print(f"Listening on {MY_IP}:{MY_PORT}")
        print(f"Expecting models only from predecessor: {PREDECESSOR}")

        while True:
            conn = None
            try:
                conn, addr = s.accept()
                conn.settimeout(RECEIVE_TIMEOUT)

                sender_ip = addr[0]

                if sender_ip != PREDECESSOR:
                    print(f"⚠ Ignoring unexpected sender {sender_ip}, expected {PREDECESSOR}")
                    conn.close()
                    continue

                data = b""
                while True:
                    packet = conn.recv(RECV_BUF)
                    if not packet:
                        break
                    data += packet

                msg = pickle.loads(data)
                sender = msg.get("sender", "unknown")

                with lock:
                    received_models.append(msg)

                print(f"↑ Received model from peer {sender} @ {sender_ip} ({len(data)//1024} KB)")

                del data
                gc.collect()

            except Exception as e:
                print(f"⚠ Receive error: {e}")
            finally:
                if conn is not None:
                    try:
                        conn.close()
                    except Exception:
                        pass


# Start receiver
threading.Thread(target=receive_thread, daemon=True).start()
time.sleep(3)

print(f"\n{'='*70}")
print("STRICT RING NODE STARTED")
print(f"Peer ID: {PEER_ID} | IP: {MY_IP} | Port: {MY_PORT}")
print(f"Neighbor: {NEIGHBOR} | Predecessor: {PREDECESSOR}")
print(f"Model: MobileNetV2 | Batch: {BATCH_SIZE} | IMG: {IMG_SIZE}x{IMG_SIZE} | Classes: 2")
print(f"{'='*70}")

# ============== MAIN TRAINING LOOP ==============
total_start_time = time.time()

for round_num in range(1, TOTAL_ROUNDS + 1):
    round_start_time = time.time()

    print(f"\n{'='*70}")
    print(f"ROUND {round_num}/{TOTAL_ROUNDS}")
    print(f"{'='*70}")

    received_flag = 0
    accepted_flag = 0
    incoming_sender = None
    incoming_val_acc = None
    incoming_val_loss = None
    test_acc = None
    test_precision = None
    test_recall = None
    test_auc = None

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=1,
            restore_best_weights=True,
            verbose=0
        )
    ]

    history = model.fit(
        train_gen,
        validation_data=valid_gen,
        epochs=LOCAL_EPOCHS,
        class_weight=class_weights_dict,
        callbacks=callbacks,
        verbose=0
    )

    train_loss = float(history.history["loss"][-1])
    train_acc = float(history.history["accuracy"][-1])
    val_loss = float(history.history["val_loss"][-1])
    val_acc = float(history.history["val_accuracy"][-1])

    print(f"  Training:   Loss={train_loss:.4f}, Acc={train_acc:.4f}")
    print(f"  Validation: Loss={val_loss:.4f}, Acc={val_acc:.4f}")

    sent_ok = send_model()
    if not sent_ok:
        print("  Continuing training even though send failed this round.")

    time.sleep(POST_SEND_WAIT)

    with lock:
        if received_models:
            msg = received_models.pop(0)
        else:
            msg = None

    if msg is not None:
        received_flag = 1
        incoming_weights = msg["weights"]
        incoming_sender = msg.get("sender", "unknown")

        print(f"\nChecking incoming model from peer {incoming_sender}...")

        incoming_val_loss, incoming_val_acc = gate_eval(incoming_weights)

        print(f"  Current  -> Loss={val_loss:.4f}, Acc={val_acc:.4f}")
        print(f"  Incoming -> Loss={incoming_val_loss:.4f}, Acc={incoming_val_acc:.4f}")

        better = (
            incoming_val_acc >= val_acc + MIN_DELTA_ACC
            or incoming_val_loss <= val_loss - MIN_DELTA_LOSS
        )

        not_too_bad = incoming_val_acc >= val_acc - MAX_DROP_ACC

        if better and not_too_bad:
            accepted_flag = 1
            print(f"  ACCEPT ✅ blending incoming model with alpha={ALPHA_BLEND}")

            current_weights = get_model_weights()
            new_weights = blend_weights(current_weights, incoming_weights, ALPHA_BLEND)
            set_model_weights(new_weights)

            valid_gen.reset()
            blended_results = model.evaluate(valid_gen, steps=VAL_STEPS_GATE, verbose=0)
            blended_val_loss = float(blended_results[0])
            blended_val_acc = float(blended_results[1])

            print(f"  Blended   -> Loss={blended_val_loss:.4f}, Acc={blended_val_acc:.4f}")

            val_loss = blended_val_loss
            val_acc = blended_val_acc
        else:
            print("  REJECT ❌ incoming model did not satisfy gate")
    else:
        print("  No incoming model received this round.")

    if round_num % 5 == 0:
        gc.collect()
        print("  🧹 Garbage collection complete")

    if round_num % EVAL_INTERVAL == 0:
        print(f"\n[Peer {PEER_ID}] Evaluating on test set...")
        test_gen.reset()
        loss, acc, prec, rec, auc = model.evaluate(test_gen, verbose=0)

        test_acc = float(acc)
        test_precision = float(prec)
        test_recall = float(rec)
        test_auc = float(auc)

        print(f"  Accuracy:  {test_acc:.4f}")
        print(f"  Precision: {test_precision:.4f}")
        print(f"  Recall:    {test_recall:.4f}")
        print(f"  AUC:       {test_auc:.4f}")

    round_time = time.time() - round_start_time
    time_elapsed = time.time() - total_start_time

    print(f"  Round time: {round_time:.2f} sec")
    print(f"  Total elapsed: {time_elapsed:.2f} sec")

    log_metrics(
        round_num=round_num,
        train_loss=train_loss,
        train_acc=train_acc,
        val_loss=val_loss,
        val_acc=val_acc,
        received_flag=received_flag,
        accepted_flag=accepted_flag,
        incoming_sender=incoming_sender,
        incoming_val_acc=incoming_val_acc,
        incoming_val_loss=incoming_val_loss,
        send_success=int(sent_ok),
        test_acc=test_acc,
        test_precision=test_precision,
        test_recall=test_recall,
        test_auc=test_auc,
        round_time=round_time,
        time_elapsed=time_elapsed
    )

# ============== FINAL SAVE ==============
os.makedirs("saved_models", exist_ok=True)
save_path = f"saved_models/peer_{PEER_ID}_final_model.keras"
model.save(save_path)

if os.path.exists(temp_dir):
    shutil.rmtree(temp_dir)
    print(f"\n✓ Cleaned up temp directory: {temp_dir}")

print(f"\n✓ Ring training complete — model saved to {save_path}")
print(f"✓ Training log saved to: {LOG_FILE}")