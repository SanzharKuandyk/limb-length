# SPDX-License-Identifier: GPL-3.0-or-later

import bpy
import gpu
from bpy.props import BoolProperty, FloatProperty
from gpu_extras.batch import batch_for_shader

from .segment import Segment, SelectionError


FIXED_COLOR = (0.21, 0.71, 1.0, 1.0)
MOVING_COLOR = (1.0, 0.59, 0.19, 1.0)


def mesh_edit_mode(context):
    obj = context.edit_object
    return context.mode == "EDIT_MESH" and obj is not None and obj.type == "MESH"


def display_length(context, value):
    units = context.scene.unit_settings
    if units.system == "NONE":
        return f"{value:.4g} BU"
    return bpy.utils.units.to_string(units.system, "LENGTH", value * units.scale_length)


class MESH_OT_limb_length(bpy.types.Operator):
    bl_idname = "mesh.limb_length"
    bl_label = "Adjust Limb Length"
    bl_description = "Resize the segment between two selected points on the mesh"
    bl_options = {"UNDO"}

    percent: FloatProperty(
        name="Length",
        description="New length as a percentage of the distance between the cross-section centers",
        subtype="PERCENTAGE",
        default=100.0,
        min=1.0,
        soft_min=50.0,
        soft_max=150.0,
        precision=1,
        options={"SKIP_SAVE"},
    )
    swap: BoolProperty(
        name="Swap Ends",
        description="Switch which end stays fixed and which end moves",
        options={"SKIP_SAVE"},
    )

    @classmethod
    def poll(cls, context):
        return mesh_edit_mode(context)

    def prepare(self, context):
        try:
            self.segment = Segment(context.edit_object)
        except SelectionError as error:
            self.report({"WARNING"}, str(error))
            return False
        return True

    def invoke(self, context, event):
        if not self.prepare(context):
            return {"CANCELLED"}
        self.area = context.area
        if self.area and self.area.type == "VIEW_3D":
            self.guide = bpy.types.SpaceView3D.draw_handler_add(
                self.draw_guides, (), "WINDOW", "POST_VIEW"
            )
        status = context.window_manager.invoke_props_dialog(
            self, width=325, title="Adjust Limb Length", confirm_text="Apply"
        )
        if "RUNNING_MODAL" in status:
            self.check(context)
        else:
            self.cancel(context)
        return status

    def draw_guides(self):
        context = bpy.context
        segment = self.segment
        if context.area != self.area or not segment.valid(context.edit_object):
            return
        fixed, moving = (segment.last, segment.first) if self.swap else (segment.first, segment.last)
        matrix = segment.object.matrix_world
        shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        shader.bind()
        shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        shader.uniform_float("lineWidth", 2.5)
        depth_test = gpu.state.depth_test_get()
        try:
            gpu.state.depth_test_set("NONE")
            for section, color in ((fixed, FIXED_COLOR), (moving, MOVING_COLOR)):
                coordinates = [matrix @ point for point in section.guide_points()]
                shader.uniform_float("color", color)
                batch_for_shader(shader, "LINES", {"pos": coordinates}).draw(shader)
        finally:
            gpu.state.depth_test_set(depth_test)

    def remove_guides(self, context):
        if getattr(self, "guide", None) is not None:
            bpy.types.SpaceView3D.draw_handler_remove(self.guide, "WINDOW")
            self.guide = None
        if context.area:
            context.area.tag_redraw()

    def draw(self, context):
        layout = self.layout
        layout.prop(self, "percent")
        layout.prop(self, "swap")
        before = self.segment.length
        after = before * self.percent / 100
        layout.label(text=f"{display_length(context, before)}  →  {display_length(context, after)}")
        if self.segment.hidden_at_moving_end(self.swap):
            layout.label(text="Unhide the moving side or swap ends", icon="ERROR")
        elif getattr(self, "guide", None) is not None:
            layout.label(text="Blue end stays fixed. Orange end moves.")

    def check(self, context):
        if not self.segment.valid(context.edit_object):
            return False
        if self.segment.hidden_at_moving_end(self.swap):
            self.segment.set_length(100, self.swap)
        else:
            self.segment.set_length(self.percent, self.swap)
        if context.area:
            context.area.tag_redraw()
        return True

    def execute(self, context):
        if not hasattr(self, "segment") and not self.prepare(context):
            return {"CANCELLED"}
        if not self.segment.valid(context.edit_object):
            self.cancel(context)
            self.report({"WARNING"}, "The edit mesh changed during the adjustment")
            return {"CANCELLED"}
        if self.percent == 100:
            self.cancel(context)
            return {"CANCELLED"}
        if self.segment.hidden_at_moving_end(self.swap):
            self.cancel(context)
            self.report({"WARNING"}, "Unhide the moving side or swap ends")
            return {"CANCELLED"}
        self.segment.set_length(self.percent, self.swap)
        self.remove_guides(context)
        return {"FINISHED"}

    def cancel(self, context):
        if hasattr(self, "segment") and self.segment.valid(context.edit_object):
            self.segment.set_length(100, self.swap)
        self.remove_guides(context)


class VIEW3D_PT_limb_length(bpy.types.Panel):
    bl_label = "Limb Length"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Limb Length"

    @classmethod
    def poll(cls, context):
        return mesh_edit_mode(context)

    def draw(self, context):
        layout = self.layout
        layout.label(text="Select one vertex at each end.")
        layout.label(text="Fixed end, then moving end.")
        layout.operator_context = "INVOKE_DEFAULT"
        layout.operator(MESH_OT_limb_length.bl_idname, icon="DRIVER_DISTANCE")


CLASSES = (MESH_OT_limb_length, VIEW3D_PT_limb_length)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
