#ifndef INC_HOTFISH_PROPERTYBAG_HPP
#define INC_HOTFISH_PROPERTYBAG_HPP

#include <cmath>
#include <concepts>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <ranges>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace hotfish::canvas {

using EventHandler = std::function<void()>;

/// A read-only view of an owned or borrowed binding value. User types can
/// provide property(const T&, string_view), toString(const T&), toFloat(const T&)
/// and toInt(const T&) in their own namespace. Lists can be standard ranges.
class PropertyValue {
public:
    PropertyValue() = default;

    template <typename T>
        requires (!std::same_as<std::remove_cvref_t<T>, PropertyValue>)
    explicit PropertyValue(T&& value)
        : impl(std::make_shared<Model<std::decay_t<T>>>(std::forward<T>(value))) {}

    template <typename T>
    static PropertyValue borrow(const T& value) { return PropertyValue(std::cref(value)); }

    explicit operator bool() const { return bool(impl); }

    friend PropertyValue property(const PropertyValue& value, std::string_view name) {
        return value.impl ? value.impl->lookup(name) : PropertyValue{};
    }

    friend std::string toString(const PropertyValue& value) {
        return value.require().stringValue();
    }

    friend double toFloat(const PropertyValue& value) {
        return value.require().floatValue();
    }

    friend std::int64_t toInt(const PropertyValue& value) {
        return value.require().intValue();
    }

    std::vector<PropertyValue> elements() const { return require().listValues(); }

private:
    friend class PropertyBag;

    struct Interface {
        virtual ~Interface() = default;
        virtual PropertyValue lookup(std::string_view name) const = 0;
        virtual std::string stringValue() const = 0;
        virtual double floatValue() const = 0;
        virtual std::int64_t intValue() const = 0;
        virtual std::vector<PropertyValue> listValues() const = 0;
        virtual PropertyValue withText(std::string_view path, std::string_view text) const = 0;
    };

    std::shared_ptr<const Interface> impl;

    const Interface& require() const {
        if (!impl)
            throw std::invalid_argument("missing property");
        return *impl;
    }

    static std::int64_t checkedInteger(long double number) {
        constexpr long double limit = 9223372036854775808.0L;
        if (!(number >= -limit && number < limit) || std::trunc(number) != number)
            throw std::invalid_argument("expected an integer");
        return static_cast<std::int64_t>(number);
    }

    template <typename T> static const T& unwrap(const T& value) { return value; }
    template <typename T> static const T& unwrap(std::reference_wrapper<T> value) {
        return value.get();
    }

    template <typename T>
    struct Model final : Interface {
        T value;
        explicit Model(T value) : value(std::move(value)) {}

        PropertyValue lookup(std::string_view name) const override {
            const auto& object = unwrap(value);
            if constexpr (requires { property(object, name); })
                return PropertyValue(property(object, name));
            return {};
        }

        std::string stringValue() const override {
            const auto& object = unwrap(value);
            using Object = std::remove_cvref_t<decltype(object)>;
            if constexpr (requires { std::string(toString(object)); })
                return std::string(toString(object));
            else if constexpr (std::convertible_to<decltype(object), std::string_view>)
                return std::string(std::string_view(object));
            else if constexpr (std::same_as<Object, bool>)
                return object ? "true" : "false";
            else if constexpr (std::is_arithmetic_v<Object>)
                return std::to_string(object);
            throw std::invalid_argument("expected a string");
        }

        double floatValue() const override {
            const auto& object = unwrap(value);
            using Object = std::remove_cvref_t<decltype(object)>;
            if constexpr (requires { static_cast<double>(toFloat(object)); })
                return static_cast<double>(toFloat(object));
            else if constexpr (requires { static_cast<double>(toInt(object)); })
                return static_cast<double>(toInt(object));
            else if constexpr (std::is_arithmetic_v<Object>)
                return static_cast<double>(object);
            throw std::invalid_argument("expected a number");
        }

        std::int64_t intValue() const override {
            const auto& object = unwrap(value);
            using Object = std::remove_cvref_t<decltype(object)>;
            if constexpr (requires { static_cast<long double>(toInt(object)); })
                return checkedInteger(static_cast<long double>(toInt(object)));
            else if constexpr (std::is_integral_v<Object>) {
                if constexpr (std::is_unsigned_v<Object>)
                    if (object > std::numeric_limits<std::int64_t>::max())
                        throw std::invalid_argument("integer is out of range");
                return static_cast<std::int64_t>(object);
            } else
                return checkedInteger(floatValue());
        }

        std::vector<PropertyValue> listValues() const override {
            const auto& object = unwrap(value);
            if constexpr (std::ranges::input_range<decltype(object)> &&
                          !std::convertible_to<decltype(object), std::string_view>) {
                std::vector<PropertyValue> result;
                if constexpr (std::ranges::sized_range<decltype(object)>)
                    result.reserve(std::ranges::size(object));
                for (const auto& item : object)
                    result.emplace_back(item);
                return result;
            }
            throw std::invalid_argument("expected an ordered list");
        }

        PropertyValue withText(std::string_view path, std::string_view text) const override {
            if constexpr (std::copy_constructible<T> && requires(T& object) { setProperty(object, path, text); }) {
                auto copy = value;
                setProperty(copy, path, text);
                return PropertyValue(std::move(copy));
            }
            throw std::invalid_argument("expected a writable parent property");
        }
    };
};

/// An owning, CPU-side dictionary for Canvas values and named event handlers.
class PropertyBag {
public:
    template <typename T>
    PropertyBag& set(std::string_view name, T&& value) {
        if constexpr (std::convertible_to<T, std::string_view>)
            properties.insert_or_assign(std::string(name),
                                        PropertyValue(std::string(std::forward<T>(value))));
        else
            properties.insert_or_assign(std::string(name), PropertyValue(std::forward<T>(value)));
        return *this;
    }

    PropertyBag& setEventHandler(std::string_view name, EventHandler handler) {
        handlers.insert_or_assign(std::string(name), std::move(handler));
        return *this;
    }

    friend PropertyValue property(const PropertyBag& bag, std::string_view name) {
        auto it = bag.properties.find(name);
        return it == bag.properties.end() ? PropertyValue{} : it->second;
    }

    friend EventHandler eventHandler(const PropertyBag& bag, std::string_view name) {
        auto it = bag.handlers.find(name);
        return it == bag.handlers.end() ? EventHandler{} : it->second;
    }

    /// Write a string to a binding path. Intermediate properties must already exist and be writable.
    friend void setProperty(PropertyBag& bag, std::string_view path, std::string_view text) {
        auto dot = path.find('.');
        if (dot == path.npos) {
            bag.set(path, text);
            return;
        }
        auto parent = bag.properties.find(path.substr(0, dot));
        if (parent == bag.properties.end())
            throw std::invalid_argument("missing parent property '" + std::string(path.substr(0, dot)) + "'");
        parent->second = parent->second.require().withText(path.substr(dot + 1), text);
    }

private:
    std::map<std::string, PropertyValue, std::less<>> properties;
    std::map<std::string, EventHandler, std::less<>> handlers;
};

} // namespace hotfish::canvas

#endif
