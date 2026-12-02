#ifndef INC_HOTFISH_CANVAS_INTERNAL_HPP
#define INC_HOTFISH_CANVAS_INTERNAL_HPP

#include <hotfish/canvas.hpp>

namespace hotfish::canvas::detail {

inline std::string_view trim(std::string_view text) {
    const auto first = text.find_first_not_of(" \t\r\n");
    if (first == text.npos)
        return {};
    return text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

[[noreturn]] inline void fail(const SourceLocation& source, std::string message) {
    if (!source.file.empty())
        message = source.file.string() + ":" + std::to_string(source.line) + ":" +
                  std::to_string(source.column) + ": " + message;
    throw std::runtime_error(std::move(message));
}

inline bool identifier(std::string_view value) {
    auto letter = [](char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_'; };
    if (value.empty() || !letter(value.front()))
        return false;
    for (char c : value)
        if (!letter(c) && (c < '0' || c > '9'))
            return false;
    return true;
}

inline void validatePath(std::string_view path, const SourceLocation& source) {
    for (;;) {
        const auto dot = path.find('.');
        if (!identifier(path.substr(0, dot)))
            fail(source, "invalid binding path '" + std::string(path) + "'");
        if (dot == path.npos)
            return;
        path.remove_prefix(dot + 1);
    }
}

inline std::string_view bindingPath(std::string_view expression, const SourceLocation& source) {
    if (!expression.starts_with("${") || !expression.ends_with('}'))
        fail(source, "expected a binding of the form ${name}");
    auto path = expression.substr(2, expression.size() - 3);
    validatePath(path, source);
    return path;
}

template <typename Visitor>
void visitTextParts(std::string_view text, const SourceLocation& source, Visitor&& visit) {
    for (auto start = text.find("${"); start != text.npos; start = text.find("${")) {
        if (start != 0)
            visit(text.substr(0, start), false);
        auto end = text.find('}', start + 2);
        if (end == text.npos)
            fail(source, "unterminated text binding");
        visit(bindingPath(text.substr(start, end - start + 1), source), true);
        text.remove_prefix(end + 1);
    }
    if (!text.empty())
        visit(text, false);
}

template <typename Callback>
decltype(auto) resolve(const PropertyValue& scope, std::string_view path, Callback& callback) {
    auto dot = path.find('.');
    auto result = property(scope, path.substr(0, dot));
    if (dot == path.npos)
        return callback(result);
    return resolve(result, path.substr(dot + 1), callback);
}

} // namespace hotfish::canvas::detail

#endif
