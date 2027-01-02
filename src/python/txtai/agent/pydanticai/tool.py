"""
Tool module
"""

from pydantic_ai import Tool

from ..tool import MCPTool


class PydanticTool:
    """
    Converts txtai agent tools to Pydantic AI tools.
    """

    # Input types that map directly to JSON schema types
    TYPES = ["array", "boolean", "integer", "null", "number", "object", "string"]

    @staticmethod
    def create(tool):
        """
        Creates a Pydantic AI tool from a txtai agent tool.

        Args:
            tool: txtai agent tool

        Returns:
            Pydantic AI tool
        """

        # Keep the complete MCP schema so local references can resolve against its root $defs.
        schema = tool.inputschema if isinstance(tool, MCPTool) else PydanticTool.schema(tool.inputs)

        # pylint: disable=W0108
        return Tool.from_schema(
            lambda **kwargs: tool(**kwargs),
            name=tool.name,
            description=tool.description,
            json_schema=schema,
        )

    @staticmethod
    def schema(inputs):
        """
        Builds a JSON schema from tool inputs.

        Args:
            inputs: tool inputs dictionary

        Returns:
            JSON schema
        """

        properties, required = {}, []
        for name, config in inputs.items():
            # Unknown types (i.e. any) accept any value. Other JSON schema keys, such as allowed values and
            # array item types, are kept so the model sees the same arguments as the tool accepts.
            dtype = PydanticTool.types(config.get("type"))
            parameter = {"type": dtype} if dtype else {}
            parameter.update((key, value) for key, value in config.items() if key not in ("type", "description", "nullable"))
            if config.get("description"):
                parameter["description"] = config["description"]

            properties[name] = parameter

            # Nullable inputs are optional
            if not config.get("nullable"):
                required.append(name)

        return {"type": "object", "properties": properties, "required": required}

    @staticmethod
    def types(value):
        """
        Normalizes a JSON schema type or list of types.

        Args:
            value: input type value

        Returns:
            valid JSON schema type or None
        """

        if value in PydanticTool.TYPES:
            return value

        if isinstance(value, list) and value and all(x in PydanticTool.TYPES for x in value):
            unique = list(dict.fromkeys(value))
            return unique[0] if len(unique) == 1 else unique

        return None
