import 'package:hive/hive.dart';

part 'message_model.g.dart';

@HiveType(typeId: 1)
enum MessageRole {
  @HiveField(0)
  user,
  @HiveField(1)
  assistant,
  @HiveField(2)
  system,
}

@HiveType(typeId: 2)
class MessageModel extends HiveObject {
  @HiveField(0)
  final MessageRole role;

  @HiveField(1)
  String content;

  @HiveField(2)
  final DateTime timestamp;

  @HiveField(3)
  String? imageBase64;

  @HiveField(4)
  String? imageMimeType;

  MessageModel({
    required this.role,
    required this.content,
    DateTime? timestamp,
    this.imageBase64,
    this.imageMimeType,
  }) : timestamp = timestamp ?? DateTime.now();

  bool get isUser => role == MessageRole.user;
  bool get isAssistant => role == MessageRole.assistant;
  bool get isSystem => role == MessageRole.system;

  String _contentForModel() {
    if (role != MessageRole.assistant) return content;

    final marker = RegExp(
      r'<\\|channel\\|?>\\s*(thought|analysis|final)\\s*|<channel\\|>',
      caseSensitive: false,
    );
    if (!marker.hasMatch(content)) return content;

    final answer = StringBuffer();
    var channel = 'final';
    var cursor = 0;
    for (final match in marker.allMatches(content)) {
      if (channel == 'final' && match.start > cursor) {
        answer.write(content.substring(cursor, match.start));
      }
      channel = match.group(1)?.toLowerCase() ?? 'final';
      cursor = match.end;
    }
    if (channel == 'final' && cursor < content.length) {
      answer.write(content.substring(cursor));
    }
    return answer.toString().trim();
  }

  Map<String, String> toLlamaMessage() {
    return {
      'role': role.name,
      'content': _contentForModel(),
    };
  }
}
