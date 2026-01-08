/**
 * Sample React Native App
 * https://github.com/facebook/react-native
 *
 * @format
 */

import { useState } from 'react';
import { StatusBar, StyleSheet, Text, TouchableOpacity, View, Dimensions } from 'react-native';
import { useTensorflowModel } from 'react-native-fast-tflite';
import { useResizePlugin } from 'vision-camera-resize-plugin';
import {
  SafeAreaProvider,
  useSafeAreaInsets,
} from 'react-native-safe-area-context';
import { Camera, useCameraDevice, useCameraPermission, useFrameProcessor } from 'react-native-vision-camera';
import Svg, { Circle, Line } from 'react-native-svg';
import { Worklets } from 'react-native-worklets-core';

const { width: SCREEN_WIDTH, height: SCREEN_HEIGHT } = Dimensions.get('window');

// MediaPipe Pose landmarks connections (skeleton)
const SKELETON_CONNECTIONS = [
  [11, 12], [11, 13], [13, 15], [12, 14], [14, 16], // Upper body
  [11, 23], [12, 24], [23, 24], // Torso
  [23, 25], [24, 26], [25, 27], [26, 28], [27, 29], [28, 30], [27, 31], [28, 32], [30, 32], [29, 31] // Lower body
];

function App() {
  return (
    <SafeAreaProvider>
      <StatusBar barStyle='default' />
      <AppContent />
    </SafeAreaProvider>
  );
}

function AppContent() {
  const safeAreaInsets = useSafeAreaInsets();
  const device = useCameraDevice('front');
  const [cameraActive, setCameraActive] = useState(false)
  const [landmarks, setLandmarks] = useState<number[]>([]);
  const { hasPermission, requestPermission } = useCameraPermission()

  const model = useTensorflowModel(
    require('./src/assets/pose_landmark_full.tflite'),
    'nnapi'
  );
  const { resize } = useResizePlugin();

  const updateLandmarks = Worklets.createRunOnJS((newLandmarks: number[]) => {
    if (landmarks.length === 0 && newLandmarks.length > 0) {
      console.log('JS: Received first landmarks. Point0:', newLandmarks[0], newLandmarks[1]);
    }
    setLandmarks(newLandmarks);
  });

  const frameProcessor = useFrameProcessor((frame) => {
    'worklet';
    const actualModel = model.model;
    if (actualModel != null) {
      try {
        const resized = resize(frame, {
          scale: { width: 256, height: 256 },
          pixelFormat: 'rgb',
          dataType: 'float32',
        });
        const data = actualModel.runSync([resized]);

        if (data && data.length > 0) {
          // data[0] is the Float32Array of landmarks
          const raw = data[0];
          const pts = [];
          for (let i = 0; i < 33; i++) {
            // Normalizar de 0-255 a 0-1
            let x = Number(raw[i * 5]) / 256;
            let y = Number(raw[i * 5 + 1]) / 256;

            // Espejo para cámara frontal
            x = 1 - x;

            pts.push(x, y);
          }
          updateLandmarks(pts);
        }
      } catch (e) {
        console.error("El error es:", e)
      }
    }
  }, [model.model, resize, updateLandmarks]);

  const handlePress = async () => {
    if (!hasPermission) {
      const permission = await requestPermission();
      if (permission) setCameraActive(true);
    } else {
      setCameraActive(true);
    }
  }

  if (device == null) return <Text style={styles.text}>No device</Text>

  return (
    <>
      {cameraActive ? (
        <View style={StyleSheet.absoluteFill}>
          <Camera
            style={StyleSheet.absoluteFill}
            device={device}
            isActive={cameraActive}
            video
            audio={false}
            frameProcessor={frameProcessor}
          />
          <Svg
            style={StyleSheet.absoluteFill}
            viewBox={`0 0 ${SCREEN_WIDTH} ${SCREEN_HEIGHT}`}
          >
            {landmarks.length >= 66 && SKELETON_CONNECTIONS.map(([p1, p2], i) => (
              <Line
                key={`l-${i}`}
                x1={landmarks[p1 * 2] * SCREEN_WIDTH}
                y1={landmarks[p1 * 2 + 1] * SCREEN_HEIGHT}
                x2={landmarks[p2 * 2] * SCREEN_WIDTH}
                y2={landmarks[p2 * 2 + 1] * SCREEN_HEIGHT}
                stroke="#00FF00"
                strokeWidth="3"
              />
            ))}
            {landmarks.length >= 66 && Array.from({ length: 33 }).map((_, i) => (
              <Circle
                key={`c-${i}`}
                cx={landmarks[i * 2] * SCREEN_WIDTH}
                cy={landmarks[i * 2 + 1] * SCREEN_HEIGHT}
                r="6"
                fill="red"
              />
            ))}
          </Svg>

          <TouchableOpacity
            style={[styles.closeButton, { top: safeAreaInsets.top + 12 }]}
            onPress={() => setCameraActive(false)}
          >
            <Text style={styles.closeText}>✕</Text>
          </TouchableOpacity>
        </View>
      ) : (
        <View style={styles.welcomeContainer}>
          <Text style={styles.text}>Bienvenido</Text>
          <TouchableOpacity style={styles.button} onPress={handlePress}>
            <Text style={styles.buttonText}>Iniciar</Text>
          </TouchableOpacity>
        </View>
      )}
    </>
  );
}

const styles = StyleSheet.create({
  closeButton: {
    position: 'absolute',
    right: 16,
    backgroundColor: 'rgba(0,0,0,0.6)',
    width: 44,
    height: 44,
    borderRadius: 22,
    justifyContent: 'center',
    alignItems: 'center',
    zIndex: 10
  },
  closeText: {
    color: 'white',
    fontSize: 20,
    fontWeight: 'bold'
  },
  welcomeContainer: {
    flex: 1,
    justifyContent: 'center',
    alignItems: 'center'
  },
  text: {
    fontSize: 32,
    fontWeight: 'bold'
  },
  button: {
    backgroundColor: '#FF0000',
    padding: 16,
    borderRadius: 8,
    alignItems: 'center',
    marginTop: 32,
  },
  buttonText: {
    color: '#ffffff',
    fontSize: 24,
    fontWeight: 'bold'
  }
});

export default App;
