import 'package:flutter_test/flutter_test.dart';
import 'package:portable_ai_flutter/models/message_model.dart';

void main() {
  test('assistant history keeps final answer but excludes thought channel', () {
    final message = MessageModel(
      role: MessageRole.assistant,
      content: '<|channel>thought\\nprivate draft<channel|>Final answer',
    );

    expect(message.toLlamaMessage()['content'], 'Final answer');
  });

  test('assistant history keeps ordinary text without channel markers', () {
    final message = MessageModel(
      role: MessageRole.assistant,
      content: 'Ordinary response',
    );

    expect(message.toLlamaMessage()['content'], 'Ordinary response');
  });

  test('user messages are not channel-parsed', () {
    const raw = '<|channel>thought literal user text';
    final message = MessageModel(role: MessageRole.user, content: raw);

    expect(message.toLlamaMessage()['content'], raw);
  });
}
