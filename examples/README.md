# Demonstration gallery

All nine standalone demo clips are local MiniMax H3 renders. Each runs for 5.167 seconds at 1344 × 768 and 24 FPS, with AAC stereo audio. The public V105 package produced Skyfall Dragon, Demon Titan, Sword Dash, Rooftop Sprint, The Wayward Shadow, Clockwork Fox, Rain-soaked City and Zero Gravity. Neon Coffee Robot comes from the earlier local V105 implementation.

## Skyfall Dragon

Noira leaps from a collapsing skybridge, runs along falling debris and cuts through a mechanical dragon's plasma jaw in midair. This reference-to-video render keeps her face and outfit from a single photo through one continuous shot.

[MP4](skyfall-dragon/demo.mp4) · [Run record](skyfall-dragon/benchmark.json) · [Prompt](skyfall-dragon/prompt.txt) · Native 32B · 538.210 s end to end

## Demon Titan

Red lightning fills the hall as Noira transforms into an armored, horned titan.

https://github.com/user-attachments/assets/4ecacb84-7c83-43fb-a509-970ff577bc3d

[MP4](demon-titan/demo.mp4) · [Run record](demon-titan/benchmark.json) · Native 32B · 562.440 s end to end

## Sword Dash

Noira races through a neon-lit city as sparks fly from the drones around her.

https://github.com/user-attachments/assets/0a67dba6-ccb8-4e54-b53a-218658f1f851

[MP4](sword-dash/demo.mp4) · [Run record](sword-dash/benchmark.json) · Native 32B · 603.830 s end to end

## Rooftop Sprint

Noira sprints across a rain-slick rooftop above the neon skyline.

https://github.com/user-attachments/assets/b52da136-322c-416e-b04b-4802301e0a26

[MP4](rooftop-sprint/demo.mp4) · [Run record](rooftop-sprint/benchmark.json) · Native 32B · 590.824 s end to end

## The Wayward Shadow

Noira’s shadow breaks away on a moonlit street. This reference-to-video test translates her silhouette into black-and-white rubber hose animation.

https://github.com/user-attachments/assets/3dad3da9-e654-42d2-b6b1-6f6da1808911

[MP4](wayward-shadow/demo.mp4) · [Run record](wayward-shadow/benchmark.json) · Native 32B · 562.090 s end to end

## Neon Coffee Robot

A neon arcade, a coffee cup and a robot on wheels. This is the native 32B version of the coffee scene used in the encoder comparison.

https://github.com/user-attachments/assets/9b27cf03-00be-4b38-b3fe-fd9c82c7b3de

[MP4](demo-02.mp4) · [Native 32B benchmark](../benchmarks/v105_local_coffee_098.json) · 557.329 s end to end

## Clockwork Fox

A stop-motion-inspired scene with a brass fox, turning gears and warm workshop light.

https://github.com/user-attachments/assets/d790d096-e3b6-45f4-ac32-993bb8243517

[MP4](demo-03.mp4) · Native 32B · Text to video · 542.203 s end to end

## Rain-soaked City

A cyclist rides past a lit shopfront on a wet street. The prompt specifies one continuous camera move through the scene.

https://github.com/user-attachments/assets/49e2b954-82fb-48d6-bd4d-9976361eca2f

[MP4](rain-soaked-city/demo.mp4) · [Prompt](rain-soaked-city/prompt.txt) · [Run record](rain-soaked-city/benchmark.json) · 534.782 s end to end

## Zero Gravity

Noira floats inside a spacecraft as water droplets drift around her, with Earth visible outside.

https://github.com/user-attachments/assets/3bdeaefc-7b2e-452b-8558-ca971b1037f0

[MP4](zero-gravity/demo.mp4)

## Cybernetic Showdown - robot duel comparison

Same reference-conditioned scene and seed. Compare fine armor, hair and facial details and listen to each original audio track. The creator subjectively prefers BF16 detail and sound naturalness in this example.

[Full INT8 + V4 MP4](cybernetic-showdown/full-int8-v4.mp4) - 344.065 s

https://github.com/user-attachments/assets/44fbf5ce-e8eb-4520-baa7-6e763f5dc0bb

[BF16 + V105 MP4](cybernetic-showdown/bf16-v105.mp4) - 589.109 s

https://github.com/user-attachments/assets/833eed58-350e-410f-9214-c09d8fab01ee

- [Prompt](cybernetic-showdown/prompt.txt) - [Benchmark](cybernetic-showdown/benchmark.json)

## Neon Rampage - dynamic action comparison

Matched scene and conditioning: sprint, slide, jump and drone strike. Pruned INT8 has V4 bypassed; BF16 has V4 and V105 enabled.

[Pruned INT8 MP4](neon-rampage/pruned-int8.mp4) - 671.775 s

https://github.com/user-attachments/assets/a1904c59-3190-4e27-be9a-87064c607596

[BF16 + V105 MP4](neon-rampage/bf16-v105.mp4) - 564.467 s

https://github.com/user-attachments/assets/3cb33287-1146-4cc0-b8c1-699e0e3eda4e

- [Prompt](neon-rampage/prompt.txt) - [Benchmark](neon-rampage/benchmark.json)

[Back to the project](../README.md) · [Validation and test conditions](../VALIDATION.md)
